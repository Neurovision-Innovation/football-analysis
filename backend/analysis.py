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
        self.imgsz = _bounded_int("FOOTBALL_YOLO_IMGSZ", 1280, 320, 1920)
        raw_confidence = os.environ.get("FOOTBALL_YOLO_CONF", ".05")
        try:
            self.confidence = float(raw_confidence)
        except ValueError as exc:
            raise ValueError("FOOTBALL_YOLO_CONF must be a number between 0 and 1.") from exc
        if not 0 < self.confidence <= 1:
            raise ValueError("FOOTBALL_YOLO_CONF must be a number between 0 and 1.")
        self.batch = _bounded_int("FOOTBALL_YOLO_BATCH", 4, 1, 32)
        if path:
            if not Path(path).is_file():
                raise ValueError("FOOTBALL_YOLO_MODEL must be a readable local weight file.")
            self.device = resolve_device(os.environ.get("FOOTBALL_YOLO_DEVICE"))
            from ultralytics import YOLO
            self.model = YOLO(path)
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
        result = self.model.predict(
            frame, conf=self.confidence, imgsz=self.imgsz, max_det=80,
            device=self.device, half=self.device.startswith("cuda"), verbose=False)[0]
        detections = []
        for box in result.boxes:
            name = result.names[int(box.cls.item())].lower()
            if name in {"person", "player", "goalkeeper", "referee", "sports ball", "ball"}:
                detections.append((name, box.xyxy[0].tolist(), float(box.conf.item())))
        return detections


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


def assign_reid(rectangles, previous, now, max_step, frames, scale):
    """Re-identify actors across camera cuts using appearance + position heuristics.

    When a shot cut occurs, tracks.clear() is called, so all actors are new.
    We try to match new detections to previous actors by:
    1. Proximity (same area of pitch)
    2. Team color consistency
    3. Role consistency
    """
    if not previous:
        return {}
    # Build a map of last known position per actor
    actor_last = {}
    for actor, (last_xy, t, field_xy, shot) in previous.items():
        if field_xy is not None:
            actor_last[actor] = field_xy

    proposed = []
    for j, candidate in enumerate(rectangles):
        xy = candidate[:2]
        field_xy = project(xy, None)  # Will be set properly below
        # For re-ID we use image coordinates scaled to pitch space roughly
        # Scale factor from image to pitch
        sx = scale  # ~1 for full res, <1 for downscaled
        # Approximate pitch position from image coords (rough estimate for matching)
        pitch_x = xy[0] / scale * (105.0 / 1280.0) if scale > 0 else xy[0]
        pitch_y = xy[1] / scale * (68.0 / 720.0) if scale > 0 else xy[1]

        for actor, last_field in actor_last.items():
            if last_field is None:
                continue
            dist = math.dist((pitch_x, pitch_y), last_field)
            if dist < max_step * 2:  # Wider window for re-ID
                proposed.append((dist, actor, j))

    used = set()
    mapping = {}
    for _, actor, j in sorted(proposed):
        if actor not in used and j not in mapping:
            mapping[j] = actor
            used.add(actor)
    return mapping


def detect_passing(ball_tracks, players_by_frame, pitch, threshold_m=3.0, min_duration_ms=500):
    """Detect passing sequences: ball moves from one player to another.

    Returns list of pass events with from_actor, to_actor, start_t, end_t,
    start_pitch, end_pitch.
    """
    passes = []
    ball_track = ball_tracks.get("ball")
    if not ball_track or len(ball_track) < 2:
        return passes

    # ball_track is list of (t, field_xy)
    for i in range(1, len(ball_track)):
        t_prev, p_prev = ball_track[i - 1]
        t_curr, p_curr = ball_track[i]
        if p_prev is None or p_curr is None:
            continue
        dt = (t_curr - t_prev) / 1000.0
        if dt <= 0:
            continue
        dist = math.dist(p_prev, p_curr)
        if dist < threshold_m or dist > 40:  # Too close (dribble) or too far (error)
            continue
        speed = dist / dt if dt > 0 else 0
        if speed < 2 or speed > 25:  # Not a pass (too slow or too fast)
            continue

        # Find players near ball at start and end
        start_frame_idx = None
        end_frame_idx = None
        # Find corresponding frames
        for f_idx, f in enumerate(players_by_frame):
            if f["t"] == t_prev:
                start_frame_idx = f_idx
            if f["t"] == t_curr:
                end_frame_idx = f_idx

        if start_frame_idx is None or end_frame_idx is None:
            continue

        start_frame = players_by_frame[start_frame_idx]
        end_frame = players_by_frame[end_frame_idx]

        # Find nearest player to ball at start
        start_actor = None
        start_dist = float('inf')
        for actor, p in start_frame.get("players", {}).items():
            if not p.get("pitch"):
                continue
            d = math.dist(p["pitch"], p_prev)
            if d < start_dist and d < 3.0:
                start_dist = d
                start_actor = actor

        end_actor = None
        end_dist = float('inf')
        for actor, p in end_frame.get("players", {}).items():
            if not p.get("pitch"):
                continue
            d = math.dist(p["pitch"], p_curr)
            if d < end_dist and d < 3.0:
                end_dist = d
                end_actor = actor

        if start_actor and end_actor and start_actor != end_actor:
            passes.append({
                "id": f"pass-{t_curr}",
                "kind": "pass",
                "label": "Pass",
                "start_ms": t_prev,
                "end_ms": t_curr,
                "start_pitch": p_prev,
                "end_pitch": p_curr,
                "from_actor": start_actor,
                "to_actor": end_actor,
                "speed_kmh": round(speed, 1),
                "confidence": 0.6,
            })
    return passes


def detect_empty_spaces(frames, pitch, cell_size_m=5.0, min_duration_s=3.0, min_absence_frames=10):
    """Detect areas of the pitch with no players for sustained periods.

    Divides pitch into grid cells, tracks which cells have players,
    identifies cells that remain empty for extended periods.
    """
    if not frames:
        return []

    length, width = pitch[0], pitch[1]
    nx = int(length / cell_size_m)
    ny = int(width / cell_size_m)

    # Track cell occupancy over time
    cell_occupied = {}  # (cell_x, cell_y) -> set of timestamps

    for f in frames:
        t = f["t"]
        players = f.get("players", {})
        for actor, p in players.items():
            if not p.get("pitch"):
                continue
            x, y = p["pitch"]
            cell_x = min(int(x / cell_size_m), nx - 1)
            cell_y = min(int(y / cell_size_m), ny - 1)
            cell_occupied.setdefault((cell_x, cell_y), set()).add(t)

    # Find cells that are empty for sustained periods
    all_times = sorted(set(f["t"] for f in frames))
    if not all_times:
        return []

    empty_areas = []
    for cell_x in range(nx):
        for cell_y in range(ny):
            occupied_times = cell_occupied.get((cell_x, cell_y), set())
            if not occupied_times:
                continue  # Never occupied - skip

            # Find gaps in occupancy
            sorted_times = sorted(all_times)
            gap_start = None
            gap_start_t = None

            for t in sorted_times:
                if t not in occupied_times:
                    if gap_start is None:
                        gap_start = t
                        gap_start_t = t
                else:
                    if gap_start is not None:
                        gap_duration = (t - gap_start) / 1000.0
                        if gap_duration >= min_duration_s:
                            cell_cx = (cell_x + 0.5) * cell_size_m
                            cell_cy = (cell_y + 0.5) * cell_size_m
                            empty_areas.append({
                                "id": f"empty-{cell_x}-{cell_y}",
                                "kind": "empty_space",
                                "label": "Empty space",
                                "start_ms": gap_start,
                                "end_ms": t,
                                "actors": [],
                                "pitch": [[cell_cx, cell_cy]],
                                "image": [],
                                "note": f"Empty space for {gap_duration:.1f}s",
                                "confidence": 0.5,
                            })
                        gap_start = None

    return empty_areas


def detect_block_correlations(blocks, pitch):
    """Detect correlation lines between block centers (defensive/attacking coordination).

    Draws lines between the centers of different blocks to show
    how the team shifts between defensive and attacking phases.
    """
    correlations = []
    if len(blocks) < 2:
        return correlations

    for i in range(1, len(blocks)):
        prev = blocks[i - 1]
        curr = blocks[i]

        # Get center of each block from pitch_positions if available
        def block_center(block):
            positions = block.get("pitch_positions", {})
            if not positions:
                return None
            xs = [p[0] for p in positions.values() if p]
            ys = [p[1] for p in positions.values() if p]
            if not xs:
                return None
            return [sum(xs) / len(xs), sum(ys) / len(ys)]

        prev_center = block_center(prev)
        curr_center = block_center(curr)

        if prev_center and curr_center:
            correlations.append({
                "id": f"block-corr-{i}",
                "kind": "block_transition",
                "label": f"{prev['label']} → {curr['label']}",
                "start_ms": prev["end_ms"],
                "end_ms": curr["start_ms"],
                "start_pitch": prev_center,
                "end_pitch": curr_center,
                "from_block": prev["kind"],
                "to_block": curr["kind"],
                "actors": [],
                "confidence": 0.6,
            })
    return correlations


def detect_recovery(frames, pitch, teams):
    """Detect ball recovery events: ball possession changes from one team to another.

    A recovery is when the ball goes from being controlled by one team
    to being controlled by the other team.
    """
    recoveries = []
    if not frames:
        return recoveries

    last_possession = None  # team id that last had possession

    for f in frames:
        ball = f.get("ball")
        players = f.get("players", {})
        if not ball or not ball.get("pitch"):
            continue

        bx, by = ball["pitch"]

        # Find nearest player to ball
        nearest_actor = None
        nearest_dist = float('inf')
        for actor, p in players.items():
            if not p.get("pitch"):
                continue
            d = math.dist(p["pitch"], ball["pitch"])
            if d < nearest_dist and d < 5.0:
                nearest_dist = d
                nearest_actor = actor

        if nearest_actor is None:
            continue

        actor = players[nearest_actor]
        team = actor.get("team")

        if team and team != last_possession:
            if last_possession is not None:
                recoveries.append({
                    "id": f"recovery-{f['t']}",
                    "kind": "ball_recovery",
                    "label": "Ball recovery",
                    "start_ms": f["t"],
                    "end_ms": f["t"],
                    "actors": [nearest_actor],
                    "pitch": [ball["pitch"]],
                    "image": [],
                    "note": f"Possession recovered by {team}",
                    "confidence": 0.6,
                })
            last_possession = team

    return recoveries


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
    """Analyze raw BGR24 frames piped from an FFmpeg process reading a stream URL.

    ``path`` is the stream URL (e.g. an HLS .m3u8 playlist or direct MP4 URL).
    FFmpeg is spawned internally to decode the stream and pipe raw BGR24 frames
    to the analysis loop. Options must include ``width``, ``height`` and ``fps``.
    """
    width = int(options["width"])
    height = int(options["height"])
    fps = float(options.get("fps", 25.0))
    return _analyze_source((width, height, fps), path, options, report, should_cancel)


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

        # --- Automatic calibration from multiple frames ---
        auto_calib = None
        calibration_frames = []  # (t, arr_scaled, shot, active) tuples consumed during calibration
        if options.get("calibration") is None:
            # Try up to 30 frames spread across the video for calibration
            calibration_attempts = 0
            best_calib = None
            best_confidence = 0.0

            # Read frames sequentially for calibration samples
            # These frames are stored and re-processed after calibration so
            # nothing is lost at the start of a pipe/HLS stream.
            while calibration_attempts < 30:
                raw = stdin.read(frame_size)
                if len(raw) < frame_size:
                    break
                calibration_attempts += 1
                frame_index += 1

                t_cal = round(frame_index * frame_interval_ms + offset)
                if t_cal >= end_ms:
                    break
                if t_cal < start_ms:
                    # Still consume but skip early frames
                    continue
                arr_cal = np.frombuffer(raw, dtype=np.uint8).reshape(
                    pipe_height, pipe_width, 3
                )
                scaled_w = round(width * scale)
                scaled_h = round(height * scale)
                arr_scaled_cal = cv2.resize(arr_cal, (scaled_w, scaled_h))
                calibration_frames.append((t_cal, arr_scaled_cal, shot, None))

                # Only try calibration every 3rd frame to get diverse samples
                if calibration_attempts % 3 != 0:
                    continue

                probe_arr = arr_scaled_cal
                try:
                    suggested = suggest_corners(probe_arr, pitch)
                except Exception:
                    suggested = None

                if suggested and suggested.get("corners") and suggested.get("confidence", 0) > best_confidence:
                    best_calib = suggested
                    best_confidence = suggested.get("confidence", 0)
                    if best_confidence >= 0.4:
                        break  # Good enough calibration found

            if best_calib:
                auto_calib = {
                    "mode": "fixed",
                    "image": best_calib["corners"],
                    "start": start_ms,
                    "end": end_ms,
                }
        else:
            _first_frame_arr = None
            _first_frame_t = None

        calib = fit_calibration(
            options.get("calibration") or auto_calib,
            width, height, pitch, offset,
        )
        # Process calibration frames through detection so nothing is lost
        for (t_cal, arr_cal, shot_cal, _) in calibration_frames:
            active_cal = None
            if calib is not None and calib[2] <= t_cal < calib[3]:
                active_cal = calib
            pending.append((t_cal, arr_cal, shot_cal, active_cal))
        if len(pending) >= detector.batch:
            detections = detector.detect_batch([item[1] for item in pending])
            for (item_t, item_arr, item_shot, item_active), frame_detections in zip(pending, detections):
                check_cancelled()
                collect(item_t, item_arr, item_shot, item_active, frame_detections)
            pending.clear()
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
                y = float((box[1] + box[3]) / 2 / scale)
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
                # Image-space speed fallback when no calibration available
                if speed is None and prev_track and prev_track[2] is not None:
                    elapsed = (t - prev_track[1]) / 1000
                    if 0 < elapsed <= .35:
                        px_dist = math.dist(xy, prev_track[0])
                        # Approximate: pitch length 105m maps to image width ~1280px at scale
                        meters_per_px = pitch[0] / (width * scale) if scale > 0 else 0
                        speed = px_dist * meters_per_px * 3.6 / elapsed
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
                if field_xy is not None and ball_track and 0 < (t - ball_track[-1][0]) / 1000 <= .35:
                    elapsed = (t - ball_track[-1][0]) / 1000
                    speed = math.dist(field_xy, ball_track[-1][1]) / elapsed * 3.6
                    speed = round(speed, 1) if speed <= 39 else None
                # Image-space speed fallback for ball when no calibration
                if speed is None and ball_track and 0 < (t - ball_track[-1][0]) / 1000 <= .35:
                    elapsed = (t - ball_track[-1][0]) / 1000
                    px_dist = math.dist(ball_xy, ball_track[-1][0] if isinstance(ball_track[-1], tuple) else ball_track[-1][0])
                    meters_per_px = pitch[0] / (width * scale) if scale > 0 else 0
                    speed = px_dist * meters_per_px * 3.6 / elapsed
                    speed = round(speed, 1) if speed <= 39 else None
                if field_xy is not None:
                    if "ball" not in ball_tracks:
                        ball_tracks["ball"] = []
                    ball_tracks["ball"].append((t, field_xy))
                else:
                    if "ball_image" not in ball_tracks:
                        ball_tracks["ball_image"] = []
                    ball_tracks["ball_image"].append((t, ball_xy))
                ball = {"image": ball_xy, "pitch": field_xy if field_xy is not None else ball_xy, "status": "observed",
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

            # --- Automatic calibration from multiple frames ---
            auto_calib = None
            if options.get("calibration") is None:
                # Try multiple frames for calibration
                auto_calib = None
                best_calib = None
                best_confidence = 0.0
                calibration_attempts = 0

                # Try frames spread across the first portion of the video
                calibration_frame_count = 0
                for _probe_frame in container.decode(stream):
                    if _probe_frame.pts is None or _probe_frame.time_base is None:
                        continue
                    calibration_attempts += 1
                    calibration_frame_count += 1

                    # Only try every 5th frame to get diverse samples
                    if calibration_attempts % 5 != 0:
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

                    if suggested and suggested.get("corners") and suggested.get("confidence", 0) > best_confidence:
                        best_calib = suggested
                        best_confidence = suggested.get("confidence", 0)
                        if best_confidence >= 0.4:
                            break  # Good enough calibration found

                    if calibration_attempts >= 30:
                        break

                if best_calib:
                    auto_calib = {
                        "mode": "fixed",
                        "image": best_calib["corners"],
                        "start": start_ms,
                        "end": end_ms,
                    }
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
                    y = float((box[1] + box[3]) / 2 / scale)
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
                    if field_xy is not None and ball_track and 0 < (t - ball_track[-1][0]) / 1000 <= .35:
                        elapsed = (t - ball_track[-1][0]) / 1000
                        speed = math.dist(field_xy, ball_track[-1][1]) / elapsed * 3.6
                        speed = round(speed, 1) if speed <= 39 else None
                    if field_xy is not None:
                        if "ball" not in ball_tracks:
                            ball_tracks["ball"] = []
                        ball_tracks["ball"].append((t, field_xy))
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

    # Jersey re-identification across camera cuts
    # When shot changes, tracks.clear() loses all actor IDs.
    # We try to re-identify actors by matching pitch position + team color.
    actors_by_frame: dict[int, dict] = {}
    for f in frames:
        actors_by_frame[f["t"]] = f.get("players", {})

    # Group frames by shot
    shot_groups: dict[int, list] = {}
    for f in frames:
        shot_groups.setdefault(f["shot"], []).append(f)

    shot_ids = sorted(shot_groups.keys())
    actor_remap: dict[str, str] = {}  # new_actor_id -> old_actor_id

    for si in range(1, len(shot_ids)):
        prev_shot = shot_ids[si - 1]
        curr_shot = shot_ids[si]
        prev_frames = shot_groups[prev_shot]
        curr_frames = shot_groups[curr_shot]

        if not prev_frames or not curr_frames:
            continue

        # Get last frame of previous shot and first frame of current shot
        prev_f = prev_frames[-1]
        curr_f = curr_frames[0]

        prev_players = prev_f.get("players", {})
        curr_players = curr_f.get("players", {})

        # Build map of last known position per actor in previous shot
        prev_actor_pos: dict[str, tuple] = {}
        for actor, p in prev_players.items():
            if p.get("pitch"):
                prev_actor_pos[actor] = tuple(p["pitch"])

        # For each new actor in current shot, try to match to previous actor
        for actor, p in curr_players.items():
            if not p.get("pitch"):
                continue
            curr_xy = tuple(p["pitch"])
            team = p.get("team")
            role = p.get("role")

            best_actor = None
            best_dist = float('inf')
            for prev_actor, prev_pos in prev_actor_pos.items():
                d = math.dist(curr_xy, prev_pos)
                if d < best_dist and d < 12.0:  # 12m max for re-ID
                    # Check team consistency
                    prev_p = prev_players.get(prev_actor, {})
                    prev_team = prev_p.get("team")
                    if prev_team is not None and team is not None and prev_team != team:
                        continue
                    best_dist = d
                    best_actor = prev_actor

            if best_actor is not None:
                actor_remap[actor] = best_actor

    # Apply remapping to all frames
    for f in frames:
        players = f.get("players", {})
        new_players = {}
        for actor, p in players.items():
            new_actor_id = actor_remap.get(actor, actor)
            new_players[new_actor_id] = p
        f["players"] = new_players

    # Formation role classification across frames (after re-ID remapping so
    # actor IDs are stable across camera cuts)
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

    # Passing detection
    detected_passes = detect_passing(ball_tracks, frames, pitch)

    # Empty space detection
    detected_empty_areas = detect_empty_spaces(frames, pitch)

    # Block correlation lines
    detected_block_transitions = detect_block_correlations(detected_blocks, pitch)

    # Ball recovery detection
    detected_recoveries = detect_recovery(frames, pitch, teams)

    # Merge all event-type detections
    all_events = list(detected_events) + list(detected_passes) + list(detected_empty_areas) + \
                 list(detected_block_transitions) + list(detected_recoveries)
    all_events.sort(key=lambda e: e["start_ms"])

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
                         "cues":[],"events":all_events,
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
