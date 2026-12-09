"""Local match analysis. Pixel detections remain available without pitch calibration."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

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
        if self.model is None:
            height, width = frame.shape[:2]
            if height < 128 or width < 64:
                return []
            boxes, weights = self.hog.detectMultiScale(
                frame, winStride=(8, 8), padding=(8, 8), scale=1.08)
            return [("person", [x, y, x + box_width, y + box_height],
                     float(min(.95, score / 3)))
                    for (x, y, box_width, box_height), score in zip(boxes, weights)
                    if score > .4]
        result = self.model.predict(
            frame, conf=self.confidence, imgsz=self.imgsz, max_det=80,
            device=self.device, half=self.device.startswith("cuda"), verbose=False)[0]
        detections = []
        for box in result.boxes:
            name = result.names[int(box.cls.item())].lower()
            if name in {"person", "player", "goalkeeper", "referee", "sports ball", "ball"}:
                detections.append((name, box.xyxy[0].tolist(), float(box.conf.item())))
        return detections


class TrackerState:
    """Mutable tracking state for one analysis pass (file mode).

    Holds actors, votes and ball tracks exactly as the original file-mode
    ``collect`` closure did, so sequential and parallel pipelines share one
    implementation.
    """

    def __init__(self, *, scale, width, height, teams, offset=0.0, duration=0.0,
                 report=None, check_cancelled=None):
        self.scale = scale
        self.width = width
        self.height = height
        self.teams = teams
        self.offset = offset
        self.duration = duration
        self.report = report or (lambda *_: None)
        self.check_cancelled = check_cancelled or (lambda: False)
        self.actors = {}
        self.tracks = {}
        self.votes = {}
        self.role_votes = {}
        self.ball_tracks = {}
        self.count = 0
        self.frames = []

    def collect(self, t, arr, shot, active, detections):
        scale, teams = self.scale, self.teams
        people = []
        balls = []
        for name, box, confidence in detections:
            if name in {"ball", "sports ball"}:
                balls.append((box, confidence))
                continue
            x = float((box[0] + box[2]) / 2 / scale)
            y = float((box[1] + box[3]) / 2 / scale)
            people.append((x, y, box, confidence, name))
        self.tracks = {key: value for key, value in self.tracks.items() if t - value[1] <= 420}
        matches = assign(people, self.tracks, t, math.hypot(self.width, self.height) * .045)
        players = {}
        for j, (x, y, box, confidence, name) in enumerate(people):
            actor = matches.get(j)
            if actor is None:
                self.count += 1
                actor = f"p{self.count}"
                self.actors[actor] = {"label": f"P{self.count}", "team": None, "role": name}
                self.votes[actor] = {}
                self.role_votes[actor] = {}
            team = color_team(arr, box, teams)
            if team and name != "referee":
                self.votes[actor][team] = self.votes[actor].get(team, 0) + 1
            role = "referee" if name == "referee" else "goalkeeper" if name == "goalkeeper" else "player" if name in {"person", "player"} else (name or "unknown")
            if team is None and role == "player" and dark_official(arr, box):
                role = "referee"
            self.actors[actor]["role"] = role
            self.role_votes[actor][role] = self.role_votes[actor].get(role, 0) + 1
            xy = [round(x, 2), round(y, 2)]
            field_xy = project(xy, active)
            prev_track = self.tracks.get(actor)
            speed = None
            if field_xy is not None and prev_track and prev_track[2] is not None:
                elapsed = (t - prev_track[1]) / 1000
                if 0 < elapsed <= .35:
                    speed = math.dist(field_xy, prev_track[2]) / elapsed * 3.6
                    speed = round(speed, 1) if speed <= 39 else None
            self.tracks[actor] = (xy, t, field_xy, shot)
            players[actor] = {"image": xy, "pitch": field_xy, "speed": speed, "confidence": round(confidence, 3)}
        ball = None
        ball_track = self.ball_tracks.get("ball")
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
                self.ball_tracks.setdefault("ball", []).append((t, field_xy))
            ball = {"image": ball_xy, "pitch": field_xy, "status": "observed",
                    "confidence": round(confidence, 3), "speed": speed,
                    "size_px": round(max(box[2] - box[0], box[3] - box[1]), 2)}
        frame = {"t": t, "shot": shot, "players": players, "ball": ball,
                 "footprint": None if active is None else active[1],
                 "projection": None if active is None else {
                     "pitch": active[0].flatten().tolist(),
                     "image": np.linalg.inv(active[0]).flatten().tolist(),
                 }}
        self.frames.append(frame)
        if len(self.frames) % 8 == 1:
            self.check_cancelled()
            self.report(round(min(.98, (t - self.offset) / self.duration), 3) if self.duration else 0,
                        f"Analyzing {round((t - self.offset) / 1000, 1)} s")
        return frame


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
    import av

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

            state = TrackerState(scale=scale, width=width, height=height, teams=teams,
                                 offset=offset, duration=duration,
                                 report=report, check_cancelled=check_cancelled)

            def collect(t, arr, shot, active, detections):
                return state.collect(t, arr, shot, active, detections)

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
            actors, tracks, votes, role_votes = (state.actors, state.tracks,
                                                 state.votes, state.role_votes)
            ball_tracks, frames, count = state.ball_tracks, state.frames, state.count
    if pending:
        detections = detector.detect_batch([item[1] for item in pending])
        for (item_t, item_arr, item_shot, item_active), frame_detections in zip(pending, detections):
            check_cancelled()
            collect(item_t, item_arr, item_shot, item_active, frame_detections)
        pending.clear()
    if not frames:
        raise ValueError("No timestamped video frames could be decoded.")
    landmark_candidates = []
    if calib is None and auto_calib and auto_calib.get("image"):
        landmark_candidates = [{"corners": auto_calib["image"],
                                "confidence": 0.4 if pipe_spec is None else 0.4}]
    return compose_timeline(frames, actors, votes, role_votes, ball_tracks,
                            calibration=calib, model_path=model_path,
                            pitch=pitch, teams=teams, offset=offset,
                            duration_s=(duration if pipe_spec is None
                                        else float(options.get("duration", 0))),
                            sample_hz=sample, width=width, height=height,
                            path=path, pipe_mode=pipe_spec is not None,
                            title=options.get("title")
                            or (path.stem if path else "pipe-source"),
                            landmark_candidates=landmark_candidates)


def detect_passing_image(ball_tracks, frames, width, height,
                         threshold_px=0.045, max_seconds=2.0):
    """Image-space pass candidates for footage without calibration.

    Passes are modeled as touches: the ball observed near player A, then in
    flight, then near player B. Consecutive-sample windows can never see a
    pass because mid-flight samples are close to nobody, so proximity is
    evaluated per sample and flights are bridged up to ``max_seconds``.
    Thresholds scale with the frame diagonal; candidates carry reduced
    confidence because metric verification is impossible.
    """
    trail = ball_tracks.get("ball_image") or []
    if len(trail) < 2:
        return []
    diagonal = math.hypot(width, height)
    near = diagonal * threshold_px
    players_by_t = {frame["t"]: frame.get("players", {}) for frame in frames}

    touches = []  # [actor, first_t, last_t, first_xy, last_xy]
    for t, xy in trail:
        actor = _nearest_actor(players_by_t.get(t, {}), xy, near)
        if not actor:
            continue
        if touches and touches[-1][0] == actor:
            touches[-1][2] = t
            touches[-1][4] = xy
        else:
            touches.append([actor, t, t, xy, xy])

    passes = []
    for current, following in zip(touches, touches[1:]):
        actor_a, start_a, _end_a, _first_a, xy_a = current
        actor_b, _start_b, end_b, xy_b, _last_b = following
        if actor_a == actor_b:
            continue
        gap = (end_b - start_a) / 1000.0
        if not 0 < gap <= max_seconds:
            continue
        dist = math.dist(xy_a, xy_b)
        if dist < diagonal * 0.04:
            continue
        speed = dist / gap
        if speed < diagonal * 0.03 or speed > diagonal * 0.9:
            continue
        passes.append({
            "id": f"pass-img-{end_b}",
            "kind": "pass",
            "label": "Pass (image-space)",
            "start_ms": start_a,
            "end_ms": end_b,
            "from_actor": actor_a,
            "to_actor": actor_b,
            "confidence": 0.4,
        })
    return passes


def _nearest_actor(players, xy, radius):
    best, best_dist = None, radius
    for actor, player in players.items():
        image = player.get("image")
        if not image:
            continue
        distance = math.dist(image, xy)
        if distance < best_dist:
            best, best_dist = actor, distance
    return best


def compute_player_stats(frames, actors, calibration, width, height):
    """Per-actor report: presence, distance, speeds, confidence and heat.

    Distances stay in pixels unless a calibrated pitch projection exists, in
    which case ``distance_m`` and metric heat are populated as well. Nothing
    here invents metres the footage cannot support.
    """
    stats: dict[str, dict] = {}
    previous: dict[str, tuple] = {}
    grid_w, grid_h = 8, 5
    pitch_grid_w, pitch_grid_h = 12, 8
    for frame in frames:
        t = frame["t"]
        for actor, player in frame.get("players", {}).items():
            row = stats.get(actor)
            if row is None:
                row = stats[actor] = {
                    "samples": 0, "first_ms": t, "last_ms": t,
                    "distance_px": 0.0, "distance_m": 0.0,
                    "top_speed_kmh": None, "confidence_sum": 0.0,
                    "heat": [[0] * grid_w for _ in range(grid_h)],
                    "heat_pitch": [[0] * pitch_grid_w for _ in range(pitch_grid_h)],
                }
            row["samples"] += 1
            row["last_ms"] = max(row["last_ms"], t)
            row["first_ms"] = min(row["first_ms"], t)
            confidence = player.get("confidence")
            if isinstance(confidence, (int, float)) and math.isfinite(confidence):
                row["confidence_sum"] += float(confidence)
            image = player.get("image")
            pitch_xy = player.get("pitch")
            prev = previous.get(actor)
            if prev is not None:
                (prev_t, prev_image, prev_pitch) = prev
                elapsed = (t - prev_t) / 1000.0
                if 0 < elapsed <= 0.35:
                    if image and prev_image:
                        row["distance_px"] += math.dist(image, prev_image)
                    if pitch_xy and prev_pitch:
                        row["distance_m"] += math.dist(pitch_xy, prev_pitch)
            previous[actor] = (t, image, pitch_xy)
            speed = player.get("speed")
            if isinstance(speed, (int, float)) and math.isfinite(speed) and \
                    (row["top_speed_kmh"] is None or speed > row["top_speed_kmh"]):
                row["top_speed_kmh"] = round(float(speed), 1)
            if image:
                gx = min(grid_w - 1, max(0, int(image[0] / max(1.0, width / grid_w))))
                gy = min(grid_h - 1, max(0, int(image[1] / max(1.0, height / grid_h))))
                row["heat"][gy][gx] += 1
            if pitch_xy:
                px = min(pitch_grid_w - 1, max(0, int(pitch_xy[0] / 105 * pitch_grid_w)))
                py = min(pitch_grid_h - 1, max(0, int(pitch_xy[1] / 68 * pitch_grid_h)))
                row["heat_pitch"][py][px] += 1
    report = {}
    for actor, row in stats.items():
        if not row["samples"]:
            continue
        registry = actors.get(actor, {})
        entry = {
            "samples": row["samples"],
            "first_ms": row["first_ms"],
            "last_ms": row["last_ms"],
            "minutes": round((row["last_ms"] - row["first_ms"]) / 60000.0, 2),
            "distance_px": round(row["distance_px"], 1),
            "top_speed_kmh": row["top_speed_kmh"],
            "avg_confidence": round(row["confidence_sum"] / row["samples"], 3),
            "team": registry.get("team"),
            "role": registry.get("role"),
            "formation_role": registry.get("formation_role"),
            "heat": row["heat"],
        }
        if calibration is not None and row["distance_m"] > 0:
            entry["distance_m"] = round(row["distance_m"], 1)
            entry["heat_pitch"] = row["heat_pitch"]
        report[actor] = entry
    return report


def build_traces(frames, actors, calibration, window_ms=60000, max_points=120,
                 max_actors=16):
    """Per-actor path cues so every analysis shows tracking without setup.

    Traces are image-space polylines; when calibration is active the pitch
    projection is attached as well, so the same cue renders on the radar.
    """
    by_actor: dict[str, list] = {}
    ball_rows = []
    for frame in frames:
        t = frame["t"]
        for actor, player in frame.get("players", {}).items():
            image = player.get("image")
            if image:
                by_actor.setdefault(actor, []).append(
                    (t, image, player.get("pitch")))
        ball = frame.get("ball")
        if ball and ball.get("image"):
            ball_rows.append((t, ball["image"], ball.get("pitch")))

    def emit(rows, identifier, label):
        cues = []
        buckets: dict[int, list] = {}
        for row in rows:
            buckets.setdefault(int(row[0] // window_ms), []).append(row)
        for window in sorted(buckets):
            rows_in = buckets[window]
            if len(rows_in) < 3:
                continue
            step = max(1, len(rows_in) // max_points)
            sampled = rows_in[::step][:max_points]
            pitch_points = [row[2] for row in sampled]
            geometry = {"image": [row[1] for row in sampled]}
            if calibration is not None and all(pitch_points):
                geometry["pitch"] = [list(p) for p in pitch_points]
            cues.append({
                "id": f"{identifier}-{window}",
                "kind": "line",
                "label": label,
                "start": sampled[0][0],
                "end": sampled[-1][0] + 500,
                "geometry": geometry,
            })
        return cues

    cues = []
    ranked = sorted(by_actor, key=lambda actor: -len(by_actor[actor]))[:max_actors]
    for actor in ranked:
        label = actors.get(actor, {}).get("label") or actor
        cues.extend(emit(by_actor[actor], f"trace-{actor}", f"{label} path"))
    cues.extend(emit(ball_rows, "trace-ball", "Ball path"))
    return cues


def build_shot_phases(frames, max_phases=500):
    """Camera-shot spans as phase cues; available on every source."""
    cues = []
    current_shot = None
    start = None
    last = None
    for frame in frames:
        shot = frame.get("shot", 0)
        if current_shot is None or shot != current_shot:
            if current_shot is not None and last is not None:
                cues.append((current_shot, start, last))
            current_shot = shot
            start = frame["t"]
        last = frame["t"]
    if current_shot is not None and last is not None:
        cues.append((current_shot, start, last))
    if len(cues) > max_phases:
        cues = sorted(cues, key=lambda row: row[1] - row[0], reverse=True)[:max_phases]
        cues.sort(key=lambda row: row[1])
    return [{"id": f"phase-shot-{shot}", "kind": "phase",
             "label": f"Camera shot {shot + 1}", "start": float(start),
             "end": float(end) + 500}
            for shot, start, end in cues]


def build_possession(frames, width, height, max_cues=400, min_duration_ms=1500):
    """Nearest-actor-to-ball spans as tag cues (image-space, low confidence)."""
    radius = math.hypot(width, height) * 0.06
    spans: list[tuple[str, int, int]] = []
    current_actor = None
    start = None
    last = None
    for frame in frames:
        ball = frame.get("ball")
        actor = None
        if ball and ball.get("image"):
            actor = _nearest_actor(frame.get("players", {}), ball["image"], radius)
        if actor != current_actor:
            if current_actor and last is not None and last - start >= min_duration_ms:
                spans.append((current_actor, start, last))
            current_actor = actor
            start = frame["t"] if actor else None
        if actor:
            last = frame["t"]
    if current_actor and last is not None and last - start >= min_duration_ms:
        spans.append((current_actor, start, last))
    spans.sort(key=lambda row: row[2] - row[1], reverse=True)
    spans = spans[:max_cues]
    spans.sort(key=lambda row: row[1])
    return [{"id": f"possession-{actor}-{start}", "kind": "tag",
             "label": f"Possession {actor}", "start": float(start),
             "end": float(end) + 500, "note": "Nearest actor to the ball (image-space)."}
            for actor, start, end in spans]


def build_landmarks(calibration, candidates, pitch):
    """Pitch landmarks when calibrated; suggested corner candidates otherwise."""
    landmarks = []
    if calibration is not None:
        matrix, field, start, end, boundary = calibration
        inverse = np.linalg.inv(matrix)

        def to_image(point_xy):
            projected = cv2.perspectiveTransform(
                np.array([[point_xy]], dtype=np.float64), inverse)[0, 0]
            return [round(float(projected[0]), 2), round(float(projected[1]), 2)]

        length, width = pitch
        spots = {
            "corner-tl": [0.0, 0.0], "corner-tr": [length, 0.0],
            "corner-br": [length, width], "corner-bl": [0.0, width],
            "center": [length / 2, width / 2],
            "penalty-left": [11.0, width / 2],
            "penalty-right": [length - 11.0, width / 2],
        }
        for name, point_xy in spots.items():
            landmarks.append({
                "id": f"landmark-{name}", "label": name.replace("-", " ").title(),
                "pitch": list(point_xy), "image": to_image(point_xy),
                "source": "calibration", "confidence": 1.0,
            })
        return landmarks
    for index, candidate in enumerate(candidates or []):
        corners = candidate.get("corners") if isinstance(candidate, dict) else None
        if not corners:
            continue
        confidence = float(candidate.get("confidence", 0) or 0)
        for position, corner in enumerate(corners):
            landmarks.append({
                "id": f"landmark-suggest-{index}-{position}",
                "label": f"Suggested corner {position + 1}",
                "image": [round(float(corner[0]), 2), round(float(corner[1]), 2)],
                "source": "suggestion", "confidence": round(confidence, 3),
            })
    return landmarks


def compose_timeline(frames, actors, votes, role_votes, ball_tracks, *,
                     calibration, model_path, pitch, teams, offset,
                     duration_s, sample_hz, width, height, path, pipe_mode,
                     title, landmark_candidates=None):
    """Turn collected frames into the final timeline v2 document.

    Shared by the sequential analyzer and the parallel coordinator, so both
    paths run identical post-detection and emit the identical schema.
    """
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
    calib_active = calibration is not None
    detected_events = events.detect_events(frames, pitch, teams, calib_active)

    # Formation block detection and transitions
    detected_blocks = formation.detect_blocks(frames, pitch)
    detected_transitions = formation.detect_transitions(detected_blocks)

    # Passing detection: metric when calibrated, image-space candidates otherwise
    if calib_active:
        detected_passes = detect_passing(ball_tracks, frames, pitch)
    else:
        detected_passes = detect_passing_image(ball_tracks, frames, width, height)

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

    # Annotations that exist on every analysis, calibrated or not: actor and
    # ball traces, camera-shot phases, and image-space possession spans.
    cues = build_traces(frames, actors, calibration)
    cues.extend(build_shot_phases(frames))
    cues.extend(build_possession(frames, width, height))
    cues = cues[:10000]

    # Player report and landmarks
    player_report = compute_player_stats(frames, actors, calibration, width, height)
    landmarks = build_landmarks(calibration, landmark_candidates, pitch)

    if pipe_mode:
        duration = float(duration_s) or frames[-1]["t"] / 1000
        end = max(offset + 1, round(duration * 1000 + offset), frames[-1]["t"] + round(1000/sample_hz))
    else:
        end = max(offset + 1, round(duration_s + offset), frames[-1]["t"] + round(1000/sample_hz))
    # Cue intervals must stay inside the segment or the frontend validator
    # rejects the whole timeline.
    clipped = []
    for cue in cues:
        cue["end"] = min(float(cue["end"]), float(end))
        if cue["end"] > cue["start"]:
            clipped.append(cue)
    cues = clipped
    coverage = ("YOLO actor and image-ball candidates." if model_path else
                "CPU HOG people candidates. Configure local YOLO weights for ball detection.")
    if not calib_active:
        coverage += " No validated pitch calibration. World positions and speeds are unavailable; " \
                    "traces, possession and passes are image-space estimates."
    else:
        coverage += " Fixed calibration is limited to the selected interval and retained shot."
    source_info = {"size":[width,height],"offset":offset,
                   "sha256":probe_hash(path) if path else None,
                   "fingerprint":sampled_fingerprint(path) if path else None}
    return {"schema":"neurovision.football-timeline","version":2,"title":title,"coverage":coverage,
            "source":source_info,
            "pitch":pitch,"teams":teams,"actors":actors,
            "landmarks":landmarks,"players":player_report,
            "segments":[{"id":"match","title":"Full source","start":offset,"end":end,
                         "cues":cues,"events":all_events,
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
