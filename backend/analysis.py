"""Local match analysis. Pixel detections remain available without pitch calibration."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import av
import cv2
import numpy as np

from .errors import AnalysisCancelled
from .sources import sampled_fingerprint
from . import events, formation
from .calibration import suggest_corners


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
            self.batch = _bounded_int("FOOTBALL_YOLO_BATCH", 4, 1, 32)
            names = set(self.model.names.values())
            if not names.intersection({"person", "player", "goalkeeper", "referee"}):
                raise ValueError("The YOLO model must expose person or football actor classes.")
        else:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect_batch(self, frames):
        if self.model is None:
            return [self.detect(frame) for frame in frames]
        if len(frames) <= 1:
            return [self.detect(frames[0])] if frames else []
        try:
            results = self.model.predict(
                frames, conf=self.confidence, imgsz=self.imgsz, max_det=80,
                device=self.device, half=self.device.startswith("cuda"), verbose=False)
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise RuntimeError(
                    f"GPU detection batch of {len(frames)} frames at {self.imgsz} "
                    "exceeded VRAM. Lower FOOTBALL_YOLO_BATCH or FOOTBALL_YOLO_IMGSZ."
                ) from exc
            raise
        detections = []
        for result in results:
            frame_detections = []
            for box in result.boxes:
                name = result.names[int(box.cls.item())].lower()
                if name in {"person", "player", "goalkeeper", "referee", "sports ball", "ball"}:
                    frame_detections.append((name, box.xyxy[0].tolist(), float(box.conf.item())))
            detections.append(frame_detections)
        return detections

    def detect(self, frame):
        return self.detect_batch([frame])[0]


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


def dark_official(frame, box):
    """True when a person candidate wears a very dark, low-chroma kit.

    A dark kit alone is not proof of a referee; team classification runs first
    and a confirmed team colour wins.
    """
    x1, y1, x2, y2 = (int(value) for value in box)
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        return False
    torso = frame[max(0, y1 + height // 5):y1 + height // 2,
                  max(0, x1 + width // 4):x2 - width // 4]
    if torso.size == 0:
        return False
    median = np.median(torso.reshape(-1, 3), axis=0)
    return float(median.max()) < 60 and float(median.min()) < 45


def analyze(path, options, report=lambda *_: None, should_cancel=None):
    """Analyze a local video file path.

    This is the file-based entry point. For pipe/stdin input (e.g. FFmpeg
    reading an HLS playlist), use :func:`analyze_pipe`.
    """
    return _analyze_source(None, path, options, report, should_cancel)


def analyze_pipe(path, options, report=lambda *_: None, should_cancel=None):
    """Analyze raw BGR24 frames piped to stdin from FFmpeg.

    Options must include ``width``, ``height`` and ``fps``. Reads
    ``width * height * 3`` bytes per frame from ``stdin`` (defaults to
    ``sys.stdin.buffer``).
    """
    width = int(options["width"])
    height = int(options["height"])
    fps = float(options.get("fps", 25.0))
    if stdin is None:
        stdin = sys.stdin.buffer
    return _analyze_source((width, height, fps), None, options, report, should_cancel, stdin=stdin)


def _analyze_source(pipe_spec, path, options, report=lambda *_: None,
                    should_cancel=None, stdin=None):
    """Core analysis loop shared by file and pipe input.

    ``pipe_spec`` is ``(width, height, fps)`` for pipe mode, or ``None`` for
    file mode.
    """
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
    actors, tracks, frames, votes, ball_tracks, role_votes = {}, {}, [], {}, {}, {}
    last_sample = -math.inf
    shot = 0
    count = 0
    reference = None
    pending = []

    if pipe_spec is not None:
        # Pipe mode: read raw BGR24 frames from a spawned FFmpeg process.
        pipe_width, pipe_height, pipe_fps = pipe_spec
        frame_size = pipe_width * pipe_height * 3
        _ffmpeg_proc = None
        if stdin is None:
            # Spawn FFmpeg to decode the stream URL and emit raw BGR24 frames.
            import subprocess as _subprocess
            # Build FFmpeg command with robust options for HTTP/streaming URLs
            ffmpeg_cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-nostdin",
                "-reconnect", "1",
                "-reconnect_at_eof", "1",
                "-reconnect_streamed", "1",
                "-reconnect_delay_max", "30",
                "-timeout", "5000000",  # 5 second timeout in microseconds
                "-i", path,
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{pipe_width}x{pipe_height}",
                "-r", str(pipe_fps),
                "-",
            ]
            proc = _subprocess.Popen(
                ffmpeg_cmd, stdout=_subprocess.PIPE, stderr=_subprocess.PIPE,
                bufsize=10**7,
            )
            stdin = proc.stdout
            _ffmpeg_proc = proc
        frame_interval_ms = 1000.0 / pipe_fps
        frame_index = 0
        width, height = pipe_width, pipe_height
        scale = min(1, 1280 / width, 960 / height)
        start_ms = float(options.get("start") or 0) * 1000
        end_ms = float(options.get("end") or float("inf")) * 1000

        # --- Automatic calibration from the first decoded frame ---
        auto_calib = None
        if options.get("calibration") is None:
            # Read the first frame from FFmpeg stdout for calibration
            raw = stdin.read(frame_size)
            if len(raw) == frame_size:
                probe_arr = np.frombuffer(raw, dtype=np.uint8).reshape(
                    pipe_height, pipe_width, 3
                )
                try:
                    suggested = suggest_corners(probe_arr, pitch)
                except Exception:
                    suggested = None
                if suggested and suggested.get("corners") and suggested.get("confidence", 0) >= 0.5:
                    auto_calib = {
                        "mode": "fixed",
                        "image": suggested["corners"],
                        "start": start_ms,
                        "end": end_ms,
                    }
                    # Re-process this first frame through the normal loop
                    # by prepending it to the frame stream. We store it
                    # as the first frame to process.
                    _first_frame_arr = probe_arr
                    _first_frame_t = round(frame_index * frame_interval_ms + offset)
                else:
                    _first_frame_arr = None
                    _first_frame_t = None
            else:
                _first_frame_arr = None
                _first_frame_t = None
        else:
            _first_frame_arr = None
            _first_frame_t = None

        calib = fit_calibration(
            options.get("calibration") or auto_calib,
            width, height, pitch, offset,
        )
        prev_thumb = None

        def collect(t, arr, shot, active, detections):
            nonlocal tracks, count
            people = []
            balls = []
            for name, box, confidence in detections:
                if name in {"ball", "sports ball"}:
                    balls.append((box, confidence))
                    continue
                x = float((box[0] + box[2]) / 2 / scale)
                y = float(box[3] / scale)
                people.append((x, y, box, confidence, name))
            tracks = {key: value for key, value in tracks.items() if t - value[1] <= 420}
            matches = assign(people, tracks, t, math.hypot(width, height) * .045)
            players = {}
            for j, (x, y, box, confidence, name) in enumerate(people):
                actor = matches.get(j)
                if actor is None:
                    count += 1
                    actor = f"p{count}"
                    actors[actor] = {"label": f"P{count}", "team": None, "role": name}
                    votes[actor] = {}
                    role_votes[actor] = {}
                team = color_team(arr, box, teams)
                if team and name != "referee":
                    votes[actor][team] = votes[actor].get(team, 0) + 1
                role = "referee" if name == "referee" else "goalkeeper" if name == "goalkeeper" else "player" if name in {"person", "player"} else (name or "unknown")
                if team is None and role == "player" and dark_official(arr, box):
                    role = "referee"
                actors[actor]["role"] = role
                role_votes[actor][role] = role_votes[actor].get(role, 0) + 1
                xy = [round(x, 2), round(y, 2)]
                field_xy = project(xy, active)
                prev_track = tracks.get(actor)
                speed = None
                if field_xy is not None and prev_track and prev_track[2] is not None:
                    elapsed = (t - prev_track[1]) / 1000
                    if 0 < elapsed <= .35:
                        speed = math.dist(field_xy, prev_track[2]) / elapsed * 3.6
                        speed = round(speed, 1) if speed <= 39 else None
                tracks[actor] = (xy, t, field_xy, shot)
                players[actor] = {"image": xy, "pitch": field_xy, "speed": speed, "confidence": round(confidence, 3)}
            ball = None
            ball_track = ball_tracks.get("ball")
            if balls:
                box, confidence = max(balls, key=lambda item: item[1])
                ball_xy = [round((box[0] + box[2]) / 2 / scale, 2), round((box[1] + box[3]) / 2 / scale, 2)]
                field_xy = project(ball_xy, active)
                speed = None
                if field_xy is not None and ball_track and 0 < (t - ball_track[0]) / 1000 <= .35:
                    elapsed = (t - ball_track[0]) / 1000
                    speed = math.dist(field_xy, ball_track[1]) / elapsed * 3.6
                    speed = round(speed, 1) if speed <= 39 else None
                ball_tracks["ball"] = (t, field_xy) if field_xy is not None else ball_track
                ball = {"image": ball_xy, "pitch": field_xy, "status": "observed",
                        "confidence": round(confidence, 3), "speed": speed,
                        "size_px": round(max(box[2] - box[0], box[3] - box[1]), 2)}
            frame = {"t": t, "shot": shot, "players": players, "ball": ball,
                     "footprint": None if active is None else active[1],
                     "projection": None if active is None else {
                         "pitch": active[0].flatten().tolist(),
                         "image": np.linalg.inv(active[0]).flatten().tolist(),
                     }}
            frames.append(frame)
            if len(frames) % 8 == 1:
                check_cancelled()
                duration = float("inf")
                report(round(min(.98, (t - offset) / duration), 3) if duration else 0,
                       f"Analyzing {round((t - offset) / 1000, 1)} s")
            return frame

        while True:
            check_cancelled()
            # Process the first frame that was already read for calibration
            if _first_frame_arr is not None:
                arr = _first_frame_arr
                t = _first_frame_t
                _first_frame_arr = None
                _first_frame_t = None
            else:
                raw = stdin.read(frame_size)
                if len(raw) < frame_size:
                    break
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(
                    pipe_height, pipe_width, 3
                )
                t = round(frame_index * frame_interval_ms + offset)
            if t >= end_ms:
                break
            if t < start_ms:
                frame_index += 1
                continue
            if t - last_sample < 1000 / sample - 2:
                frame_index += 1
                continue
            last_sample = t
            scaled_w = round(width * scale)
            scaled_h = round(height * scale)
            arr_scaled = cv2.resize(arr, (scaled_w, scaled_h))
            thumb = cv2.resize(cv2.cvtColor(arr_scaled, cv2.COLOR_BGR2GRAY), (160,90)).astype(np.float32)
            if prev_thumb is not None and float(np.abs(thumb-prev_thumb).mean()) > 22:
                shot += 1
                tracks.clear()
            prev_thumb = thumb
            active = None
            if calib is not None and calib[2] <= t < calib[3]:
                if reference is None:
                    reference = (shot,thumb)
                if reference[0] == shot and float(np.abs(thumb-reference[1]).mean()) < 11:
                    active = calib
            pending.append((t, arr_scaled, shot, active))
            if len(pending) >= detector.batch:
                detections = detector.detect_batch([item[1] for item in pending])
                for (item_t, item_arr, item_shot, item_active), frame_detections in zip(pending, detections):
                    check_cancelled()
                    collect(item_t, item_arr, item_shot, item_active, frame_detections)
                pending.clear()
            frame_index += 1
        # Clean up FFmpeg process
        if _ffmpeg_proc is not None:
            try:
                _ffmpeg_proc.stdout.close()
                _ffmpeg_proc.wait(timeout=10)
            except Exception:
                try:
                    _ffmpeg_proc.kill()
                except Exception:
                    pass
    else:
        # File mode: use PyAV to decode the local file.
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
            start_ms = float(options.get("start") or 0) * 1000
            end_ms = float(options.get("end") or duration) * 1000
            scale = min(1, 1280 / width, 960 / height)

            # --- Automatic calibration from the first decoded frame ---
            # If no calibration is provided, run pitch-line detection on the
            # first frame so ball pitch projection and speed estimation work
            # without manual corner marking.
            auto_calib = None
            if options.get("calibration") is None:
                try:
                    seek_ts = int(start_ms / 1000 / float(stream.time_base))
                    container.seek(seek_ts, stream=stream)
                except Exception:
                    pass
                for _probe_frame in container.decode(stream):
                    if _probe_frame.pts is None or _probe_frame.time_base is None:
                        continue
                    probe_arr = _probe_frame.reformat(
                        width=round(width * scale),
                        height=round(height * scale),
                        format="bgr24",
                    ).to_ndarray()
                    try:
                        suggested = suggest_corners(probe_arr, pitch)
                    except Exception:
                        suggested = None
                    if suggested and suggested.get("corners") and suggested.get("confidence", 0) >= 0.5:
                        auto_calib = {
                            "mode": "fixed",
                            "image": suggested["corners"],
                            "start": start_ms,
                            "end": end_ms,
                        }
                    break
                # Re-seek to the analysis start for the real decode loop
                try:
                    seek_ts = int(start_ms / 1000 / float(stream.time_base))
                    container.seek(seek_ts, stream=stream)
                except Exception:
                    pass
            calib = fit_calibration(
                options.get("calibration") or auto_calib,
                width, height, pitch, offset,
            )
            first = (container.start_time / av.time_base if container.start_time is not None else
                     stream.start_time * stream.time_base if stream.start_time is not None else None)
            prev = None

            # Seek to the analysis start position so we don't decode the entire
            # file sequentially. This is critical for long recordings.
            try:
                seek_ts = int(start_ms / 1000 / float(stream.time_base))
                container.seek(seek_ts, stream=stream)
            except Exception:
                # Seeking may not be supported by all codecs; fall back to
                # sequential decoding (slower but works everywhere).
                pass

            def collect(t, arr, shot, active, detections):
                nonlocal tracks, count
                people = []
                balls = []
                for name, box, confidence in detections:
                    if name in {"ball", "sports ball"}:
                        balls.append((box, confidence))
                        continue
                    x = float((box[0] + box[2]) / 2 / scale)
                    y = float(box[3] / scale)
                    people.append((x, y, box, confidence, name))
                tracks = {key: value for key, value in tracks.items() if t - value[1] <= 420}
                matches = assign(people, tracks, t, math.hypot(width, height) * .045)
                players = {}
                for j, (x, y, box, confidence, name) in enumerate(people):
                    actor = matches.get(j)
                    if actor is None:
                        count += 1
                        actor = f"p{count}"
                        actors[actor] = {"label": f"P{count}", "team": None, "role": name}
                        votes[actor] = {}
                        role_votes[actor] = {}
                    team = color_team(arr, box, teams)
                    if team and name != "referee":
                        votes[actor][team] = votes[actor].get(team, 0) + 1
                    role = "referee" if name == "referee" else "goalkeeper" if name == "goalkeeper" else "player" if name in {"person", "player"} else (name or "unknown")
                    if team is None and role == "player" and dark_official(arr, box):
                        role = "referee"
                    actors[actor]["role"] = role
                    role_votes[actor][role] = role_votes[actor].get(role, 0) + 1
                    xy = [round(x, 2), round(y, 2)]
                    field_xy = project(xy, active)
                    prev_track = tracks.get(actor)
                    speed = None
                    if field_xy is not None and prev_track and prev_track[2] is not None:
                        elapsed = (t - prev_track[1]) / 1000
                        if 0 < elapsed <= .35:
                            speed = math.dist(field_xy, prev_track[2]) / elapsed * 3.6
                            speed = round(speed, 1) if speed <= 39 else None
                    tracks[actor] = (xy, t, field_xy, shot)
                    players[actor] = {"image": xy, "pitch": field_xy, "speed": speed, "confidence": round(confidence, 3)}
                ball = None
                ball_track = ball_tracks.get("ball")
                if balls:
                    box, confidence = max(balls, key=lambda item: item[1])
                    ball_xy = [round((box[0] + box[2]) / 2 / scale, 2), round((box[1] + box[3]) / 2 / scale, 2)]
                    field_xy = project(ball_xy, active)
                    speed = None
                    if field_xy is not None and ball_track and 0 < (t - ball_track[0]) / 1000 <= .35:
                        elapsed = (t - ball_track[0]) / 1000
                        speed = math.dist(field_xy, ball_track[1]) / elapsed * 3.6
                        speed = round(speed, 1) if speed <= 39 else None
                    ball_tracks["ball"] = (t, field_xy) if field_xy is not None else ball_track
                    ball = {"image": ball_xy, "pitch": field_xy, "status": "observed",
                            "confidence": round(confidence, 3), "speed": speed,
                            "size_px": round(max(box[2] - box[0], box[3] - box[1]), 2)}
                frame = {"t": t, "shot": shot, "players": players, "ball": ball,
                         "footprint": None if active is None else active[1],
                         "projection": None if active is None else {
                             "pitch": active[0].flatten().tolist(),
                             "image": np.linalg.inv(active[0]).flatten().tolist(),
                         }}
                frames.append(frame)
                if len(frames) % 8 == 1:
                    check_cancelled()
                    report(round(min(.98, (t - offset) / duration), 3) if duration else 0,
                           f"Analyzing {round((t - offset) / 1000, 1)} s")
                return frame

            for frame in container.decode(stream):
                check_cancelled()
                if frame.pts is None or frame.time_base is None:
                    continue
                stamp = frame.pts * frame.time_base
                if first is None:
                    first = stamp
                t = round(float(stamp - first) * 1000 + offset)
                if t >= end_ms:
                    break
                if t < start_ms:
                    continue
                if t - last_sample < 1000 / sample - 2:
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
                pending.append((t, arr, shot, active))
                if len(pending) >= detector.batch:
                    detections = detector.detect_batch([item[1] for item in pending])
                    for (item_t, item_arr, item_shot, item_active), frame_detections in zip(pending, detections):
                        check_cancelled()
                        collect(item_t, item_arr, item_shot, item_active, frame_detections)
                    pending.clear()
                continue
    if pending:
        detections = detector.detect_batch([item[1] for item in pending])
        for (item_t, item_arr, item_shot, item_active), frame_detections in zip(pending, detections):
            check_cancelled()
            collect(item_t, item_arr, item_shot, item_active, frame_detections)
        pending.clear()
    if not frames:
        raise ValueError("No timestamped video frames could be decoded.")
    for actor, evidence in votes.items():
        ranked = sorted(evidence.items(), key=lambda item:item[1], reverse=True)
        if ranked and ranked[0][1] >= 3 and ranked[0][1] / sum(evidence.values()) >= .75:
            actors[actor]["team"] = ranked[0][0]
    for actor, evidence in role_votes.items():
        ranked = sorted(evidence.items(), key=lambda item:item[1], reverse=True)
        if ranked and ranked[0][1] >= 3 and ranked[0][1] / sum(evidence.values()) >= .75:
            actors[actor]["role"] = ranked[0][0]

    # Formation role classification across frames
    formation_role_votes: dict[str, dict[str, int]] = {}
    calibration_active = calib is not None
    for f in frames:
        players = f.get("players", {})
        frame_roles = formation.classify_formation_roles(players, pitch, teams)
        for actor, role in frame_roles.items():
            formation_role_votes.setdefault(actor, {})
            formation_role_votes[actor][role] = formation_role_votes[actor].get(role, 0) + 1
    for actor, evidence in formation_role_votes.items():
        ranked = sorted(evidence.items(), key=lambda item:item[1], reverse=True)
        if ranked:
            actors[actor]["formation_role"] = ranked[0][0]

    # Event detection
    detected_events = events.detect_events(frames, pitch, teams, calibration_active)

    # Formation block detection and transitions
    detected_blocks = formation.detect_blocks(frames, pitch)
    detected_transitions = formation.detect_transitions(detected_blocks)
    if pipe_spec is not None:
        duration = float(options.get("duration", 0)) or frames[-1]["t"] / 1000
        end = max(offset + 1, round(duration * 1000 + offset), frames[-1]["t"] + round(1000/sample))
    else:
        end = max(offset + 1, round(duration + offset), frames[-1]["t"] + round(1000/sample))
    title = options.get("title") or (path.stem if path else "pipe-source")
    coverage = ("YOLO actor and image-ball candidates." if model_path else
                "CPU HOG people candidates. Configure local YOLO weights for ball detection.")
    if calib is None:
        coverage += " No validated pitch calibration. World positions and speeds are unavailable."
    else:
        coverage += " Fixed calibration is limited to the selected interval and retained shot."
    source_info = {"size":[width,height],"offset":offset,
                   "sha256":probe_hash(path) if path else "pipe",
                   "fingerprint":sampled_fingerprint(path) if path else None}
    return {"schema":"neurovision.football-timeline","version":2,"title":title,"coverage":coverage,
            "source":source_info,
            "pitch":pitch,"teams":teams,"actors":actors,
            "segments":[{"id":"match","title":"Full source","start":offset,"end":end,
                         "cues":[],"events":detected_events,
                         "formations":detected_blocks,"tactics":detected_transitions,
                         "frames":frames}]}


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
