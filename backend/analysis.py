"""Local match analysis. Pixel detections remain available without pitch calibration."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import av
import cv2
import numpy as np

from .errors import AnalysisCancelled
from .sources import sampled_fingerprint


def probe_hash(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def resolve_device(requested: str | None = None) -> str:
    """Resolve ``auto`` to the best available torch device.

    A configured CUDA device fails loudly instead of silently falling back to
    CPU, so a deployment never claims GPU execution it did not get.
    """
    value = str(requested or "auto").strip().lower()
    if value in {"", "auto"}:
        try:
            import torch
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    if value in {"cuda", "gpu"}:
        value = "cuda:0"
    if value.startswith("cuda"):
        try:
            import torch
        except ImportError as exc:
            raise ValueError("CUDA was requested but PyTorch is not installed.") from exc
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but no CUDA device is available.")
    return value


def _bounded_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer between {low} and {high}.") from exc
    if not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}.")
    return value


def detector_label() -> str:
    """A short, honest health label for the configured detector."""
    model = os.environ.get("FOOTBALL_YOLO_MODEL")
    if not model:
        return "HOG"
    try:
        device = resolve_device(os.environ.get("FOOTBALL_YOLO_DEVICE"))
    except Exception:
        device = str(os.environ.get("FOOTBALL_YOLO_DEVICE") or "unavailable") + " (unavailable)"
    return f"YOLO {Path(model).name} {device}"


class Detector:
    def __init__(self, path):
        self.model = None
        self.device = "cpu"
        if path:
            if not Path(path).is_file():
                raise ValueError("FOOTBALL_YOLO_MODEL must be a readable local weight file.")
            self.device = resolve_device(os.environ.get("FOOTBALL_YOLO_DEVICE"))
            self.imgsz = _bounded_int("FOOTBALL_YOLO_IMGSZ", 960, 320, 1920)
            raw_confidence = os.environ.get("FOOTBALL_YOLO_CONF", ".15")
            try:
                self.confidence = float(raw_confidence)
            except ValueError as exc:
                raise ValueError("FOOTBALL_YOLO_CONF must be a number between 0 and 1.") from exc
            if not 0 < self.confidence <= 1:
                raise ValueError("FOOTBALL_YOLO_CONF must be a number between 0 and 1.")
            from ultralytics import YOLO
            self.model = YOLO(path)
            names = set(self.model.names.values())
            if not names.intersection({"person", "player", "goalkeeper", "referee"}):
                raise ValueError("The YOLO model must expose person or football actor classes.")
        else:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame):
        if self.model is not None:
            result = self.model.predict(
                frame, conf=self.confidence, imgsz=self.imgsz, max_det=80,
                device=self.device, half=self.device.startswith("cuda"),
                verbose=False)[0]
            detections = []
            for box in result.boxes:
                name = result.names[int(box.cls.item())].lower()
                if name in {"person", "player", "goalkeeper", "referee", "sports ball", "ball"}:
                    detections.append((name, box.xyxy[0].tolist(), float(box.conf.item())))
            return detections
        h, w = frame.shape[:2]
        if h < 128 or w < 64:
            return []
        boxes, weights = self.hog.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=1.08)
        return [("person", [x, y, x + width, y + height], float(min(.95, score / 3)))
                for (x, y, width, height), score in zip(boxes, weights) if score > .4]


def fit_calibration(calibration, width, height, pitch, offset):
    if not calibration:
        return None
    if calibration.get("mode") != "fixed":
        raise ValueError("Manual calibration currently requires a fixed camera.")
    image = np.array(calibration["image"], dtype=np.float64)
    field = np.array(calibration.get("pitch") or [
        [0, 0], [pitch[0], 0], pitch, [0, pitch[1]],
    ], dtype=np.float64)
    if (image.shape != (4, 2) or field.shape != (4, 2)
            or not np.isfinite(image).all() or not np.isfinite(field).all()
            or np.any(image < 0) or np.any(image > [width, height])
            or np.any(field < 0) or np.any(field > pitch)
            or not cv2.isContourConvex(image.astype(np.float32))
            or not cv2.isContourConvex(field.astype(np.float32))):
        raise ValueError("Select four corresponding convex points in matching order.")
    matrix = cv2.getPerspectiveTransform(image.astype(np.float32), field.astype(np.float32))
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10:
        raise ValueError("The calibration points are degenerate.")
    start = float(calibration.get("start", offset))
    end = float(calibration.get("end", offset))
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise ValueError("Fixed-camera calibration requires a valid time range.")
    return matrix, field.tolist(), start, end, image.astype(np.float32)


def project(xy, calibration):
    if calibration is None:
        return None
    matrix, _, _, _, boundary = calibration
    if cv2.pointPolygonTest(boundary, tuple(xy), False) < 0:
        return None
    result = cv2.perspectiveTransform(np.array([[xy]], dtype=np.float64), matrix)[0, 0]
    return np.round(result, 2).tolist() if np.isfinite(result).all() else None


def assign(rectangles, previous, now, max_step):
    proposed = []
    for j, candidate in enumerate(rectangles):
        xy = candidate[:2]
        for actor, (last_xy, t, _, _) in previous.items():
            distance = math.dist(xy, last_xy)
            if 0 < now - t <= 420 and distance < max_step:
                proposed.append((distance, actor, j))
    used = set()
    mapping = {}
    for _, actor, j in sorted(proposed):
        if actor not in used and j not in mapping:
            mapping[j] = actor
            used.add(actor)
    return mapping


def color_team(frame, box, teams):
    if not all(team.get("classify") for team in teams):
        return None
    x1, y1, x2, y2 = (int(value) for value in box)
    width, height = x2 - x1, y2 - y1
    torso = frame[max(0, y1 + height // 5):y1 + height // 2, max(0, x1 + width // 4):x2 - width // 4]
    if torso.size == 0:
        return None
    median = np.median(torso.reshape(-1, 3), axis=0)[::-1]
    references = [[int(team["color"][j:j+2],16) for j in (1,3,5)] for team in teams]
    distances = [float(np.linalg.norm(median - rgb)) for rgb in references]
    order = np.argsort(distances)
    if distances[order[0]] > 125 or distances[order[1]] - distances[order[0]] < 24:
        return None
    return teams[order[0]]["id"]


def analyze(path, options, report=lambda *_: None, should_cancel=None):
    def check_cancelled():
        if should_cancel is not None and should_cancel():
            raise AnalysisCancelled()
        return False

    check_cancelled()
    model_path = os.environ.get("FOOTBALL_YOLO_MODEL")
    detector = Detector(model_path)
    sample = min(12, max(2, float(options.get("sampleHz", 6))))
    pitch = [float(n) for n in options.get("pitch", [105,68])]
    if len(pitch) != 2 or not all(math.isfinite(n) and n > 0 for n in pitch):
        raise ValueError("Pitch dimensions must be positive.")
    offset = float(options.get("offset", 0))
    if not math.isfinite(offset):
        raise ValueError("Source offset is invalid.")
    teams = options.get("teams") or [{"id":"a","name":"Team A","color":"#101923"},
                                     {"id":"b","name":"Team B","color":"#f9d45f"}]
    actors, tracks, frames, votes = {}, {}, [], {}
    last_sample = -math.inf
    shot = 0
    count = 0
    reference = None
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("This file has no video stream.")
        stream = container.streams.video[0]
        if stream.metadata.get("rotate") not in {None, "", "0"}:
            raise ValueError("Normalize the display rotation before analyzing this source.")
        width, height = stream.codec_context.width, stream.codec_context.height
        if width <= 0 or height <= 0:
            raise ValueError("Source geometry could not be decoded.")
        duration = float(container.duration or 0) / 1000
        calib = fit_calibration(options.get("calibration"), width, height, pitch, offset)
        first = (container.start_time / av.time_base if container.start_time is not None else
                 stream.start_time * stream.time_base if stream.start_time is not None else None)
        scale = min(1, 1280 / width, 960 / height)
        prev = None
        for frame in container.decode(stream):
            check_cancelled()
            if frame.pts is None or frame.time_base is None:
                continue
            stamp = frame.pts * frame.time_base
            if first is None:
                first = stamp
            t = round(float(stamp - first) * 1000 + offset)
            if t < offset or t - last_sample < 1000 / sample - 2:
                continue
            last_sample = t
            arr = frame.reformat(width=round(width * scale), height=round(height * scale),
                                 format="bgr24").to_ndarray()
            thumb = cv2.resize(cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY), (160,90)).astype(np.float32)
            if prev is not None and float(np.abs(thumb-prev).mean()) > 22:
                shot += 1
                tracks.clear()
            prev = thumb
            active = None
            if calib is not None and calib[2] <= t < calib[3]:
                if reference is None:
                    reference = (shot,thumb)
                if reference[0] == shot and float(np.abs(thumb-reference[1]).mean()) < 11:
                    active = calib
            detections = detector.detect(arr)
            people = []
            balls = []
            for name, box, confidence in detections:
                if name in {"ball","sports ball"}:
                    balls.append((box,confidence))
                    continue
                x = float((box[0] + box[2]) / 2 / scale)
                y = float(box[3] / scale)
                people.append((x, y, box, confidence, name))
            tracks = {key: value for key,value in tracks.items() if t - value[1] <= 420}
            matches = assign(people, tracks, t, math.hypot(width,height) * .045)
            players = {}
            for j, (x, y, box, confidence, name) in enumerate(people):
                actor = matches.get(j)
                if actor is None:
                    count += 1
                    actor = f"p{count}"
                    actors[actor] = {"label":f"P{count}","team":None,"role":name}
                    votes[actor] = {}
                team = color_team(arr, box, teams)
                if team and name != "referee":
                    votes[actor][team] = votes[actor].get(team,0) + 1
                xy = [round(x,2),round(y,2)]
                field_xy = project(xy, active)
                prev_track = tracks.get(actor)
                speed = None
                if field_xy is not None and prev_track and prev_track[2] is not None:
                    elapsed = (t-prev_track[1])/1000
                    if 0 < elapsed <= .35:
                        speed = math.dist(field_xy, prev_track[2]) / elapsed * 3.6
                        speed = round(speed,1) if speed <= 39 else None
                tracks[actor] = (xy,t,field_xy,shot)
                players[actor] = {"image":xy,"pitch":field_xy,"speed":speed,"confidence":round(confidence,3)}
            ball = None
            if balls:
                box,confidence = max(balls, key=lambda x:x[1])
                ball = {"image":[round((box[0]+box[2])/2/scale,2),round((box[1]+box[3])/2/scale,2)],
                        "pitch":None,"status":"observed","confidence":round(confidence,3)}
            frames.append({"t":t,"shot":shot,"players":players,"ball":ball,
                           "footprint":None if active is None else active[1],
                           "projection":None if active is None else {
                               "pitch":active[0].flatten().tolist(),
                               "image":np.linalg.inv(active[0]).flatten().tolist(),
                           }})
            if len(frames) % 8 == 1:
                check_cancelled()
                report(round(min(.98,(t-offset)/duration),3) if duration else 0,
                       f"Analyzing {round((t-offset)/1000,1)} s")
    if not frames:
        raise ValueError("No timestamped video frames could be decoded.")
    for actor, evidence in votes.items():
        ranked = sorted(evidence.items(), key=lambda item:item[1], reverse=True)
        if ranked and ranked[0][1] >= 3 and ranked[0][1] / sum(evidence.values()) >= .75:
            actors[actor]["team"] = ranked[0][0]
    end = max(offset + 1, round(duration + offset), frames[-1]["t"] + round(1000/sample))
    title = options.get("title") or path.stem
    coverage = ("YOLO actor and image-ball candidates." if model_path else
                "CPU HOG people candidates. Configure local YOLO weights for ball detection.")
    if calib is None:
        coverage += " No validated pitch calibration. World positions and speeds are unavailable."
    else:
        coverage += " Fixed calibration is limited to the selected interval and retained shot."
    return {"schema":"neurovision.football-timeline","version":2,"title":title,"coverage":coverage,
            "source":{"size":[width,height],"offset":offset,"sha256":probe_hash(path),
                      "fingerprint":sampled_fingerprint(path)},
            "pitch":pitch,"teams":teams,"actors":actors,
            "segments":[{"id":"match","title":"Full source","start":offset,"end":end,
                         "cues":[],"frames":frames}]}


def main():
    parser = argparse.ArgumentParser(description="Generate an independent football timeline JSON.")
    parser.add_argument("video", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--options", type=Path, help="Local JSON options file")
    args = parser.parse_args()
    options = json.loads(args.options.read_text(encoding="utf-8")) if args.options else {}
    output = analyze(args.video, options, lambda progress, message: print(message, flush=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
