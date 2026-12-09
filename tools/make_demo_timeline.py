"""Build a content-rich demo timeline through the real compose path.

Three players hold a 4-block shape, the ball is passed between them, and a
fixed-camera calibration projects everything onto the pitch. The output
exercises traces, possession, image/metric passes, blocks, landmarks and the
player report in one document.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.analysis import compose_timeline, fit_calibration  # noqa: E402

CALIBRATION = {"mode": "fixed",
               "image": [[80, 80], [1200, 80], [1200, 640], [80, 640]],
               "pitch": [[0, 0], [105, 0], [105, 68], [0, 68]],
               "start": 0, "end": 60000}

# Actor pitch tracks: two defensive, one attacking; the ball travels p1 -> p2 -> p3.
ACTORS = {"p1": {"label": "P1", "team": "a", "role": "player"},
          "p2": {"label": "P2", "team": "a", "role": "player"},
          "p3": {"label": "P3", "team": "b", "role": "player"}}
PITCH_TRACKS = {
    "p1": lambda i: (20.0 + 0.05 * i, 30.0),
    "p2": lambda i: (50.0, 20.0 + 0.1 * i),
    "p3": lambda i: (85.0 - 0.05 * i, 45.0),
}


def ball_pitch(i):
    if i < 15:
        return 20.0 + 0.05 * i, 30.0          # with p1
    if i < 35:
        frac = (i - 15) / 20.0
        return 20.0 + frac * 30.0, 30.0 - frac * 10.0   # flight p1 -> p2
    if i < 50:
        return 50.0, 20.0 + 0.1 * (i - 20)    # with p2
    frac = (i - 50) / 30.0
    return 50.0 + frac * 35.0, 34.0 + frac * 11.0       # flight p2 -> p3


def main():
    import hashlib

    video = ROOT / "reports" / "demo-1280.mp4"
    digest = hashlib.file_digest(video.open("rb"), "sha256").hexdigest() if video.is_file() else None
    frames = []
    for index in range(80):
        t = index * 100
        # Image positions come from the inverse projection so everything is consistent.
        pitch = {actor: track(index) for actor, track in PITCH_TRACKS.items()}
        ball = ball_pitch(index)
        players = {}
        for actor, (x, y) in pitch.items():
            image = project_point(x, y)
            players[actor] = {"image": image, "pitch": [round(x, 2), round(y, 2)],
                              "speed": round(6.0 + 0.1 * (index % 10), 1),
                              "confidence": 0.9}
        frames.append({"t": t, "shot": 0, "players": players,
                       "ball": {"image": project_point(*ball),
                                "pitch": [round(ball[0], 2), round(ball[1], 2)],
                                "status": "observed", "confidence": 0.7,
                                "speed": 12.0, "size_px": 24.0},
                       "footprint": [[0, 0], [105, 0], [105, 68], [0, 68]],
                       "projection": None})
    ball_tracks = {"ball": [(f["t"], f["ball"]["pitch"]) for f in frames],
                   "ball_image": [(f["t"], f["ball"]["image"]) for f in frames]}
    fitted = fit_calibration(CALIBRATION, 1280, 720, [105, 68], 0)
    timeline = compose_timeline(frames, dict(ACTORS), {}, {}, ball_tracks,
                                calibration=fitted, model_path=None,
                                pitch=[105, 68],
                                teams=[{"id": "a", "name": "Home", "color": "#101923"},
                                       {"id": "b", "name": "Away", "color": "#f9d45f"}],
                                offset=0, duration_s=8.0, sample_hz=10,
                                width=1280, height=720, path=None, pipe_mode=False,
                                title="Demo annotation timeline")
    if digest:
        timeline["source"]["sha256"] = digest
    for frame in timeline["segments"][0]["frames"]:
        frame["projection"] = {"pitch": fitted[0].flatten().tolist(),
                               "image": None}
    out = ROOT / "reports" / "demo-timeline.json"
    out.write_text(json.dumps(timeline, indent=1), encoding="utf-8")
    segment = timeline["segments"][0]
    kinds = {}
    for cue in segment["cues"]:
        kinds[cue["kind"]] = kinds.get(cue["kind"], 0) + 1
    print(json.dumps({"landmarks": len(timeline["landmarks"]),
                      "players": len(timeline["players"]),
                      "cues": kinds, "events": len(segment["events"]),
                      "formations": len(segment["formations"]),
                      "tactics": len(segment["tactics"])}, indent=2))


def project_point(x, y):
    import cv2
    import numpy as np
    matrix = cv2.getPerspectiveTransform(
        np.array(CALIBRATION["pitch"], dtype=np.float32),
        np.array(CALIBRATION["image"], dtype=np.float32))
    point = cv2.perspectiveTransform(np.array([[[x, y]]], dtype=np.float64), matrix)[0, 0]
    return [round(float(point[0]), 2), round(float(point[1]), 2)]


if __name__ == "__main__":
    main()
