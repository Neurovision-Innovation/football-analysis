"""Batched detector and observation enrichment contracts."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

from backend import analysis


class _Box:
    def __init__(self, cls, confidence, xyxy):
        self.cls = _Value(cls)
        self.conf = _Value(confidence)
        self.xyxy = [np.asarray(xyxy, dtype=float)]


class _Value:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value

    def tolist(self):
        return list(self.value)


class _Result:
    names = {0: "person", 1: "sports ball", 2: "referee"}

    def __init__(self, boxes):
        self.boxes = boxes


class _BatchModel:
    def __init__(self):
        self.calls = []

    def predict(self, images, **kwargs):
        self.calls.append((len(images), kwargs))
        return [_Result([
            _Box(0, .91, [100, 40, 140, 170]),
            _Box(1, .82, [150 + index, 80, 158 + index, 88]),
            _Box(2, .88, [20, 40, 60, 170]),
        ]) for index, _ in enumerate(images)]


class DetectorBatchTests(unittest.TestCase):
    def test_detect_falls_back_to_hog_when_no_weights_are_configured(self):
        class _Hog:
            def detectMultiScale(self, frame, **kwargs):
                return np.array([[4, 8, 20, 40]]), np.array([3.0])

        detector = analysis.Detector.__new__(analysis.Detector)
        detector.model = None
        detector.hog = _Hog()
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        self.assertEqual(detector.detect(frame),
                         [("person", [4, 8, 24, 48], 0.95)])

    def test_detect_batch_makes_one_model_call_and_preserves_classes(self):
        detector = analysis.Detector.__new__(analysis.Detector)
        detector.model = _BatchModel()
        detector.hog = None
        detector.device = "cpu"
        detector.imgsz = 640
        detector.confidence = .15
        detector.batch = 2
        frames = [np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(2)]

        result = detector.detect_batch(frames)

        self.assertEqual(len(detector.model.calls), 1)
        self.assertEqual(detector.model.calls[0][0], 2)
        self.assertEqual([item[0] for item in result[0]], ["person", "sports ball", "referee"])
        self.assertEqual(result[1][1][1][0], 151)


def _synthetic_video(path):
    container = av.open(str(path), "w")
    stream = container.add_stream("mpeg4", rate=10)
    stream.width, stream.height, stream.pix_fmt = 320, 180, "yuv420p"
    for index in range(12):
        frame = np.full((180, 320, 3), 0, dtype=np.uint8)
        frame[:, :, 1] = 96
        frame[:, :, 0] = index * 3
        for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="bgr24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


class _AnalyzeDetector:
    batch = 3

    def __init__(self, _path):
        self.index = 0

    def detect_batch(self, frames):
        rows = []
        for _ in frames:
            offset = self.index
            self.index += 1
            rows.append([
                ("person", [100, 40, 140, 170], .91),
                ("sports ball", [150 + offset, 80, 158 + offset, 88], .82),
                ("referee", [20, 40, 60, 170], .88),
            ])
        return rows


class AnalyzeObservationTests(unittest.TestCase):
    def test_analysis_window_respects_start_and_end(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.mp4"
            _synthetic_video(video)
            options = {"sampleHz": 10, "start": 0.2, "end": 0.6}
            with patch.object(analysis, "Detector", _AnalyzeDetector):
                timeline = analysis.analyze(video, options)
        frames = timeline["segments"][0]["frames"]
        self.assertTrue(frames)
        self.assertTrue(all(200 <= frame["t"] < 600 for frame in frames))

    def test_batch_analysis_projects_the_ball_and_keeps_referee_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.mp4"
            _synthetic_video(video)
            options = {
                "sampleHz": 10,
                "pitch": [105, 68],
                "calibration": {
                    "mode": "fixed",
                    "image": [[0, 0], [320, 0], [320, 180], [0, 180]],
                    "start": 0,
                    "end": 1200,
                },
            }
            with patch.object(analysis, "Detector", _AnalyzeDetector):
                timeline = analysis.analyze(video, options)

        segment = timeline["segments"][0]
        self.assertEqual(len(segment["frames"]), 12)
        self.assertTrue(all(frame["ball"]["pitch"] is not None for frame in segment["frames"]))
        self.assertTrue(any(frame["ball"]["speed"] is not None for frame in segment["frames"][1:]))
        roles = {actor["role"] for actor in timeline["actors"].values()}
        self.assertIn("referee", roles)
        self.assertIn("player", roles)

    def test_analysis_output_includes_events_and_formations(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.mp4"
            _synthetic_video(video)
            options = {
                "sampleHz": 10,
                "pitch": [105, 68],
                "calibration": {
                    "mode": "fixed",
                    "image": [[0, 0], [320, 0], [320, 180], [0, 180]],
                    "start": 0,
                    "end": 1200,
                },
            }
            with patch.object(analysis, "Detector", _AnalyzeDetector):
                timeline = analysis.analyze(video, options)

        segment = timeline["segments"][0]
        # Events array should be present
        self.assertIn("events", segment)
        self.assertIsInstance(segment["events"], list)
        # Formations array should be present
        self.assertIn("formations", segment)
        self.assertIsInstance(segment["formations"], list)
        # Tactics (transitions) array should be present
        self.assertIn("tactics", segment)
        self.assertIsInstance(segment["tactics"], list)
        # Actors may have formation_role when classified
        for actor in timeline["actors"].values():
            if "formation_role" in actor:
                self.assertIn(actor["formation_role"],
                              {"goalkeeper", "defender", "pivot", "midfielder", "winger", "attacker"})


if __name__ == "__main__":
    unittest.main()
