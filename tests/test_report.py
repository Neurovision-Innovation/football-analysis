"""Regression tests for the always-on annotation and report layer.

These functions must produce valid, non-empty output for footage **without**
calibration (image-space estimates, marked low-confidence) and richer output
with a calibrated pitch projection.
"""
import math
import unittest

import numpy as np

from backend.analysis import (Detector, build_landmarks, build_possession,
                              build_shot_phases, build_traces,
                              compute_player_stats, detect_passing_image,
                              fit_calibration, compose_timeline)


CALIBRATION = {"mode": "fixed", "image": [[100, 100], [900, 100], [900, 620], [100, 620]],
               "pitch": [[0, 0], [105, 0], [105, 68], [0, 68]], "start": 0, "end": 60000}


def moving_frames(count=20, start=0):
    """Frames with two players and a ball moving across a 1280x720 image."""
    frames = []
    for index in range(count):
        t = start + index * 100
        frames.append({
            "t": t, "shot": 0,
            "players": {
                "p1": {"image": [200 + index * 20, 300], "pitch": None,
                       "speed": None, "confidence": 0.9},
                "p2": {"image": [800 - index * 10, 400], "pitch": None,
                       "speed": None, "confidence": 0.8},
            },
            "ball": {"image": [500 + index * 25, 350], "pitch": None,
                     "status": "observed", "confidence": 0.5, "speed": None,
                     "size_px": 20.0},
            "footprint": None, "projection": None,
        })
    return frames


class PassingImageTests(unittest.TestCase):
    def ball_tracks(self, frames):
        return {"ball_image": [(f["t"], f["ball"]["image"]) for f in frames]}

    def test_pass_detected_between_two_actors(self):
        frames = moving_frames()
        for index, frame in enumerate(frames):
            frame["players"] = {
                "p1": {"image": [400, 360], "pitch": None, "speed": None, "confidence": 0.9},
                "p2": {"image": [900, 360], "pitch": None, "speed": None, "confidence": 0.8},
            }
            frame["ball"]["image"] = [400 if index < 4 else min(900, 400 + (index - 3) * 125), 360]
        passes = detect_passing_image(self.ball_tracks(frames), frames, 1280, 720)
        self.assertTrue(passes, "a fast ball move between two players must produce a pass")
        first = passes[0]
        self.assertEqual(first["kind"], "pass")
        self.assertIn(first["from_actor"], {"p1", "p2"})
        self.assertIn(first["to_actor"], {"p1", "p2"})
        self.assertNotEqual(first["from_actor"], first["to_actor"])
        self.assertLess(first["confidence"], 0.6)

    def test_stationary_ball_produces_no_passes(self):
        frames = moving_frames()
        for frame in frames:
            frame["ball"]["image"] = [640, 360]
        self.assertEqual(detect_passing_image(self.ball_tracks(frames), frames, 1280, 720), [])


class PlayerStatsTests(unittest.TestCase):
    def test_distances_and_heat_are_reported(self):
        frames = moving_frames()
        report = compute_player_stats(frames, {"p1": {"label": "P1"}}, None, 1280, 720)
        self.assertIn("p1", report)
        row = report["p1"]
        self.assertEqual(row["samples"], 20)
        self.assertGreater(row["distance_px"], 0)
        self.assertNotIn("distance_m", row, "metric distance must stay absent without calibration")
        self.assertEqual(len(row["heat"]), 5)
        self.assertEqual(len(row["heat"][0]), 8)
        self.assertAlmostEqual(row["avg_confidence"], 0.9, places=2)

    def test_metric_distance_with_calibration(self):
        frames = moving_frames()
        for index, frame in enumerate(frames):
            for player in frame["players"].values():
                player["pitch"] = [10 + index * 0.5, 30.0]
        report = compute_player_stats(frames, {}, "calibrated", 1280, 720)
        self.assertGreater(report["p1"]["distance_m"], 0)
        self.assertEqual(len(report["p1"]["heat_pitch"]), 8)


class TraceTests(unittest.TestCase):
    def test_traces_are_capped_and_valid(self):
        frames = moving_frames(300)
        cues = build_traces(frames, {"p1": {"label": "P1"}}, None)
        self.assertTrue(cues)
        for cue in cues:
            self.assertLessEqual(len(cue["geometry"]["image"]), 120)
            self.assertRegex(cue["id"], r"^[a-zA-Z0-9_-]{1,100}$")
            self.assertGreater(cue["end"], cue["start"])

    def test_ball_trace_is_emitted(self):
        frames = moving_frames(30)
        cues = build_traces(frames, {}, None)
        self.assertTrue(any(cue["label"] == "Ball path" for cue in cues))


class PhaseAndPossessionTests(unittest.TestCase):
    def test_shot_spans_become_phase_cues(self):
        frames = moving_frames(10)
        frames += moving_frames(10, start=1000)
        for frame in frames[10:]:
            frame["shot"] = 1
        phases = build_shot_phases(frames)
        self.assertEqual(len(phases), 2)
        self.assertEqual(phases[0]["kind"], "phase")

    def test_possession_spans_nearest_actor(self):
        frames = moving_frames(30)
        for frame in frames:
            frame["players"]["p1"]["image"] = [215, 315]
            frame["ball"]["image"] = [210, 310]
        spans = build_possession(frames, 1280, 720)
        self.assertTrue(spans)
        self.assertEqual(spans[0]["kind"], "tag")
        self.assertIn("p1", spans[0]["label"])


class LandmarkTests(unittest.TestCase):
    def test_calibrated_landmarks_have_pitch_and_image(self):
        fitted = fit_calibration(CALIBRATION, 1000, 720, [105, 68], 0)
        landmarks = build_landmarks(fitted, None, [105, 68])
        self.assertEqual(len(landmarks), 7)
        corner = next(row for row in landmarks if row["id"] == "landmark-corner-tl")
        self.assertEqual(corner["pitch"], [0.0, 0.0])
        self.assertEqual(corner["image"], [100.0, 100.0])
        for row in landmarks:
            self.assertTrue(point_finite(row["image"]))

    def test_uncalibrated_suggestions_stay_marked_as_suggestions(self):
        candidates = [{"corners": [[10, 10], [630, 10], [630, 350], [10, 350]],
                       "confidence": 0.42}]
        landmarks = build_landmarks(None, candidates, [105, 68])
        self.assertEqual(len(landmarks), 4)
        for row in landmarks:
            self.assertEqual(row["source"], "suggestion")
            self.assertAlmostEqual(row["confidence"], 0.42)


def point_finite(value):
    return (isinstance(value, list) and len(value) == 2
            and all(isinstance(n, float) and math.isfinite(n) for n in value))


class ComposeTests(unittest.TestCase):
    def base_args(self, frames, calibration):
        return dict(frames=frames, actors={"p1": {"label": "P1"}, "p2": {"label": "P2"}},
                    votes={}, role_votes={}, ball_tracks={},
                    calibration=calibration, model_path=None, pitch=[105, 68],
                    teams=[{"id": "a", "name": "A", "color": "#101923"}],
                    offset=0, duration_s=3.0, sample_hz=10, width=1280, height=720,
                    path=None, pipe_mode=False, title="Unit")

    def test_timeline_is_never_empty_and_cues_stay_in_segment(self):
        frames = moving_frames(30)
        timeline = compose_timeline(**self.base_args(frames, None))
        segment = timeline["segments"][0]
        self.assertTrue(segment["cues"], "uncalibrated analysis must still emit cues")
        for cue in segment["cues"]:
            self.assertLessEqual(cue["end"], segment["end"], "cue end must stay inside the segment")
            self.assertGreaterEqual(cue["start"], segment["start"])
        self.assertTrue(timeline["landmarks"] or timeline["players"])
        self.assertIn("players", timeline)

    def test_calibrated_timeline_projects_traces_and_landmarks(self):
        frames = moving_frames(30)
        for frame in frames:
            for player in frame["players"].values():
                player["pitch"] = [20.0, 30.0]
        fitted = fit_calibration(CALIBRATION, 1000, 720, [105, 68], 0)
        timeline = compose_timeline(**self.base_args(frames, fitted))
        segment = timeline["segments"][0]
        traced = [cue for cue in segment["cues"]
                  if (cue.get("geometry") or {}).get("pitch")]
        self.assertTrue(traced, "calibrated traces must carry pitch geometry")
        self.assertEqual(len(timeline["landmarks"]), 7)


class DetectorScaleTests(unittest.TestCase):
    def test_hog_skips_tiny_frames(self):
        detector = Detector.__new__(Detector)
        detector.model = None
        detector.hog = None
        self.assertEqual(detector.detect(np.zeros((60, 40, 3), dtype=np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
