"""Parallel analysis coordinator.

The sequential analyzer in :mod:`backend.analysis` is single-pass and
single-core: one decode loop, one detector, one tracker, one post-detection
pass, then a full-file hash at the very end. For long recordings (hours of
10 Hz samples) the detector dominates and leaves every other core idle.

This module adds a coordinator/worker architecture on top of the *same*
per-frame primitives (``Detector``, ``TrackerState``, ``fit_calibration``,
``project``) so parallel results stay comparable to the sequential path:

1. The parent probes container metadata and runs auto-calibration once.
2. :func:`plan_segments` splits ``[start, end)`` into K contiguous windows.
3. Each worker decodes its window plus a warm-up overlap on the left, runs
   detection and local tracking, and writes ``chunk-<i>.json`` as a durable
   checkpoint. Re-running a job reuses valid chunks instead of redoing them.
4. :func:`merge_chunks` reconciles actor identity across chunk boundaries by
   matching players inside the overlap at identical timestamps (detections are
   deterministic, so overlap positions coincide), then concatenates frames.
5. :func:`compose_timeline` (shared with the sequential path) runs the global
   tactical detectors and emits the final timeline v2 document.

GPU detectors (YOLO) stay on one worker: batching already saturates the GPU
and multiple processes would fight over VRAM. CPU detectors (HOG) scale near
linearly with the worker count.
"""
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2

from . import analysis
from .analysis import (TrackerState, compose_timeline, fit_calibration,
                       suggest_corners)
from .errors import AnalysisCancelled
from .storage import atomic_json

MAX_WORKERS = 16
DEFAULT_OVERLAP_MS = 2000


def worker_count(model_path=None):
    """Resolve the worker count from the environment.

    ``FOOTBALL_ANALYSIS_WORKERS`` overrides the default. A YOLO model forces
    one worker because GPU batching already saturates the device; the CPU HOG
    detector defaults to one worker per free core, up to four.
    """
    if model_path:
        return 1
    raw = os.environ.get("FOOTBALL_ANALYSIS_WORKERS", "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError("FOOTBALL_ANALYSIS_WORKERS must be an integer between 1 and 16.") from exc
        if not 1 <= value <= MAX_WORKERS:
            raise ValueError("FOOTBALL_ANALYSIS_WORKERS must be an integer between 1 and 16.")
        return value
    cores = os.cpu_count() or 1
    return max(1, min(4, cores - 1))


def overlap_ms():
    """Warm-up overlap decoded before each segment, for identity stitching."""
    raw = os.environ.get("FOOTBALL_ANALYSIS_OVERLAP_MS", "").strip()
    if not raw:
        return DEFAULT_OVERLAP_MS
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError("FOOTBALL_ANALYSIS_OVERLAP_MS must be an integer between 0 and 10000.") from exc
    if not 0 <= value <= 10000:
        raise ValueError("FOOTBALL_ANALYSIS_OVERLAP_MS must be an integer between 0 and 10000.")
    return value


def plan_segments(start_ms, end_ms, workers):
    """Split ``[start_ms, end_ms)`` into contiguous, deterministic windows."""
    if not math.isfinite(start_ms) or not math.isfinite(end_ms) or end_ms <= start_ms:
        raise ValueError("Segment bounds must satisfy 0 <= start < end.")
    if not 1 <= int(workers) <= MAX_WORKERS:
        raise ValueError("Workers must be between 1 and 16.")
    workers = int(workers)
    if workers == 1:
        return [(round(start_ms), round(end_ms))]
    span = (end_ms - start_ms) / workers
    segments = []
    for index in range(workers):
        low = start_ms if index == 0 else round(start_ms + index * span)
        high = end_ms if index == workers - 1 else round(start_ms + (index + 1) * span)
        if high <= low:
            continue
        segments.append((low, high))
    return segments or [(round(start_ms), round(end_ms))]


def _cancel_flag(chunks_dir):
    return Path(chunks_dir) / "cancel.flag"


def _prober(cancel_flag):
    """A ``check_cancelled`` callback that watches a cross-process flag file."""
    def check():
        if cancel_flag.exists():
            raise AnalysisCancelled()
        return False
    return check


def _auto_calibration(path, width, height, scale, pitch, offset, sample_hz=6):
    """Probe the first frames of a file for a fixed-camera homography.

    Mirrors the sequential analyzer's bounded probe: at most 150 decoded
    frames, every fifth one offered to ``suggest_corners``.
    """
    import av

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                return None
            stream = container.streams.video[0]
            best = None
            best_confidence = 0.0
            attempts = 0
            for frame in container.decode(stream):
                if frame.pts is None or frame.time_base is None:
                    continue
                attempts += 1
                if attempts % 5 != 0:
                    continue
                probe = frame.reformat(width=round(width * scale),
                                       height=round(height * scale),
                                       format="bgr24").to_ndarray()
                try:
                    suggested = suggest_corners(probe, pitch)
                except Exception:
                    suggested = None
                if suggested and suggested.get("corners") and \
                        suggested.get("confidence", 0) > best_confidence:
                    best = suggested
                    best_confidence = suggested.get("confidence", 0)
                    if best_confidence >= 0.4:
                        break
                if attempts >= 150:
                    break
    except Exception:
        return None
    if not best:
        return None
    return {"mode": "fixed", "image": best["corners"],
            "start": round(offset), "end": round(offset + max(duration_hint(path), 1))}


def duration_hint(path):
    """Cheap container duration in seconds (0 when unavailable)."""
    import av

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                return 0.0
            return float(container.duration or 0) / 1000
    except Exception:
        return 0.0


def _chunk_fingerprint(path):
    stat = Path(path).stat()
    return f"{stat.st_size}:{int(stat.st_mtime)}"


def analyze_segment(task):
    """Worker entry point: analyze one window and checkpoint it to disk.

    Runs in a spawned process. Everything it needs travels in ``task``; the
    chunk file is the durable result so a crashed run can resume.
    """
    started = time.perf_counter()
    index = int(task["index"])
    chunks_dir = Path(task["chunks_dir"])
    chunk_path = chunks_dir / f"chunk-{index}.json"
    cancel = _prober(_cancel_flag(chunks_dir))
    cancel()

    path = task["path"]
    options = task["options"]
    sample = min(12, max(2, float(options.get("sampleHz", 6))))
    pitch = [float(n) for n in options.get("pitch", [105, 68])]
    offset = float(options.get("offset", 0))
    teams = options.get("teams") or [
        {"id": "a", "name": "Team A", "color": "#101923"},
        {"id": "b", "name": "Team B", "color": "#f9d45f"}]
    start_ms = float(task["start_ms"])
    end_ms = float(task["end_ms"])
    warmup = float(task.get("overlap_ms", 0))
    model_path = os.environ.get("FOOTBALL_YOLO_MODEL")
    detector = analysis.Detector(model_path)

    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("This file has no video stream.")
        stream = container.streams.video[0]
        width, height = stream.codec_context.width, stream.codec_context.height
        scale = min(1, 1280 / width, 960 / height)
        calib = fit_calibration(task.get("calibration"), width, height, pitch, offset)
        first = (container.start_time / av.time_base
                 if container.start_time is not None else
                 stream.start_time * stream.time_base
                 if stream.start_time is not None else None)
        try:
            seek_ts = int(max(0.0, start_ms - warmup) / 1000 / float(stream.time_base))
            container.seek(seek_ts, stream=stream)
        except Exception:
            pass

        state = TrackerState(scale=scale, width=width, height=height, teams=teams,
                             offset=offset, duration=0.0, report=None,
                             check_cancelled=cancel)
        pending = []
        last_sample = -math.inf
        prev = None
        shot = 0

        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                continue
            stamp = frame.pts * frame.time_base
            if first is None:
                first = stamp
            t = round(float(stamp - first) * 1000 + offset)
            if t >= end_ms:
                break
            if t < max(0.0, start_ms - warmup):
                continue
            if t - last_sample < 1000 / sample - 2:
                continue
            last_sample = t
            arr = frame.reformat(width=round(width * scale),
                                 height=round(height * scale),
                                 format="bgr24").to_ndarray()
            thumb = cv2.resize(cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY), (160, 90)).astype("float32")
            if prev is not None and float(abs(thumb - prev).mean()) > 22:
                shot += 1
                state.tracks.clear()
            prev = thumb
            active = None
            if calib is not None and calib[2] <= t < calib[3]:
                active = calib
            pending.append((t, arr, shot, active))
            if len(pending) >= detector.batch:
                detections = detector.detect_batch([item[1] for item in pending])
                for (item_t, item_arr, item_shot, item_active), frame_detections in zip(pending, detections):
                    cancel()
                    state.collect(item_t, item_arr, item_shot, item_active, frame_detections)
                pending.clear()
        if pending:
            detections = detector.detect_batch([item[1] for item in pending])
            for (item_t, item_arr, item_shot, item_active), frame_detections in zip(pending, detections):
                cancel()
                state.collect(item_t, item_arr, item_shot, item_active, frame_detections)
            pending.clear()

    payload = {
        "index": index,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "fingerprint": task.get("fingerprint"),
        "actors": state.actors,
        "votes": state.votes,
        "role_votes": state.role_votes,
        "ball_tracks": {key: value for key, value in state.ball_tracks.items()},
        "frames": state.frames,
        "stats": {"decoded_seconds": round(time.perf_counter() - started, 3),
                  "frames": len(state.frames)},
    }
    atomic_json(chunk_path, payload)
    return {"index": index, "path": str(chunk_path), "frames": len(state.frames),
            "actors": len(state.actors),
            "seconds": round(time.perf_counter() - started, 3)}


def _merge_votes(target, source, remap):
    for actor, evidence in source.items():
        key = remap.get(actor, actor)
        bucket = target.setdefault(key, {})
        for name, count in evidence.items():
            bucket[name] = bucket.get(name, 0) + count


def _reconcile_boundary(merged_frames, chunk_payload, threshold):
    """Map a chunk's warm-up actor IDs onto the previous chunk's actors.

    Detections are deterministic, so the same player occupies the same
    position in the previous chunk's frames and this chunk's warm-up frames
    at equal timestamps. Score every (previous, new) pair by how often they
    coincide, then greedily accept the closest matches below ``threshold``.
    """
    overlap = [f for f in chunk_payload["frames"]
               if f["t"] < chunk_payload["start_ms"]]
    if not overlap:
        return {}
    history = {}
    for frame in merged_frames:
        history.setdefault(frame["t"], []).append(frame)
    scores = {}
    for frame in overlap:
        for actor, player in frame.get("players", {}).items():
            xy = player.get("pitch") or player.get("image")
            if not xy:
                continue
            for twin in history.get(frame["t"], ()):
                for other, player2 in twin.get("players", {}).items():
                    xy2 = player2.get("pitch") or player2.get("image")
                    if not xy2:
                        continue
                    distance = math.dist(xy, xy2)
                    if distance < threshold:
                        key = (other, actor)
                        scores.setdefault(key, []).append(distance)
    remap = {}
    used = set()
    for (previous, current), distances in sorted(
            scores.items(), key=lambda item: min(item[1])):
        if previous in used or current in remap:
            continue
        used.add(previous)
        remap[current] = previous
    return remap


def _apply_remap(payload, remap):
    if not remap:
        return
    payload["actors"] = {remap.get(k, k): v for k, v in payload["actors"].items()}
    for field in ("votes", "role_votes"):
        payload[field] = {remap.get(k, k): v for k, v in payload[field].items()}
    for frame in payload["frames"]:
        frame["players"] = {remap.get(k, k): v for k, v in frame.get("players", {}).items()}


def merge_chunks(chunks, threshold_m=3.0):
    """Stitch chunk payloads into global collections, in chunk order.

    Actor IDs are renumbered deterministically (chunk order, then local ID),
    then boundary reconciliation folds identity across the warm-up overlaps.
    Warm-up frames are dropped after reconciliation so every timestamp appears
    exactly once.
    """
    chunks = sorted(chunks, key=lambda payload: payload["index"])
    frames, actors, votes, role_votes = [], {}, {}, {}
    ball_tracks = {}
    offset = 0
    diagonal = None
    for position, payload in enumerate(chunks):
        local = {actor: f"p{offset + 1 + int(actor[1:])}"
                 for actor in payload["actors"] if actor.startswith("p")}
        offset += len(payload["actors"])
        if position:
            bounds = chunks[position - 1]
            last = bounds["frames"][-1] if bounds["frames"] else None
            if last:
                widths = [p["image"][0] for p in last["players"].values() if p.get("image")]
                heights = [p["image"][1] for p in last["players"].values() if p.get("image")]
                if widths and heights:
                    span = max(widths) - min(widths), max(heights) - min(heights)
                    diagonal = math.hypot(*span)
            pixel_threshold = (diagonal or 1280.0) * 0.045
            if any(p.get("pitch") for f in payload["frames"] for p in f.get("players", {}).values()):
                pixel_threshold = threshold_m
            _apply_remap(payload, _reconcile_boundary(frames, payload, pixel_threshold))
        _apply_remap(payload, local)
        _merge_votes(votes, payload["votes"], {})
        _merge_votes(role_votes, payload["role_votes"], {})
        actors.update(payload["actors"])
        # Ball rows follow the same ownership rule as frames: a chunk owns
        # exactly [start_ms, end_ms), so warm-up duplicates disappear here too.
        for key, rows in payload["ball_tracks"].items():
            ball_tracks.setdefault(key, []).extend(
                row for row in rows if payload["start_ms"] <= row[0] < payload["end_ms"])
        frames.extend(payload["frames"])
    # Drop warm-up duplicates: keep only frames inside their own segment.
    kept, seen = [], set()
    for payload in sorted(chunks, key=lambda item: item["index"]):
        low, high = payload["start_ms"], payload["end_ms"]
        for frame in payload["frames"]:
            if low <= frame["t"] < high and frame["t"] not in seen:
                seen.add(frame["t"])
                kept.append(frame)
    kept.sort(key=lambda frame: frame["t"])
    return kept, actors, votes, role_votes, ball_tracks


def min_frames():
    """Smallest workload worth paying process-spawn costs for.

    Each spawned worker imports cv2/numpy (~10 s cold on Windows); parallel
    dispatch only pays off above roughly 1,500 sampled frames. Overrides via
    ``FOOTBALL_ANALYSIS_MIN_FRAMES``.
    """
    raw = os.environ.get("FOOTBALL_ANALYSIS_MIN_FRAMES", "").strip()
    if not raw:
        return 1500
    try:
        return max(0, int(raw))
    except ValueError as exc:
        raise ValueError("FOOTBALL_ANALYSIS_MIN_FRAMES must be a non-negative integer.") from exc


def analyze_parallel(path, options, report=lambda *_: None, should_cancel=None,
                     chunks_dir=None, workers=None):
    """Coordinator: plan, dispatch, checkpoint, merge, compose."""
    path = Path(path)
    model_path = os.environ.get("FOOTBALL_YOLO_MODEL")
    resolved = worker_count(model_path) if workers is None else int(workers)
    if resolved <= 1 or model_path:
        return analysis.analyze(path, options, report, should_cancel)

    check_cancelled = should_cancel or (lambda: False)
    check_cancelled()
    duration = duration_hint(path)
    if duration <= 0:
        return analysis.analyze(path, options, report, should_cancel)
    sample = min(12, max(2, float(options.get("sampleHz", 6))))
    pitch = [float(n) for n in options.get("pitch", [105, 68])]
    offset = float(options.get("offset", 0))
    start_ms = float(options.get("start") or 0) * 1000
    end_ms = min(duration, float(options.get("end") or duration)) * 1000
    estimated_frames = (end_ms - start_ms) / 1000 * sample
    if end_ms - start_ms < 4000 or estimated_frames < min_frames():
        return analysis.analyze(path, options, report, should_cancel)

    fingerprint = _chunk_fingerprint(path)
    chunks_path = Path(chunks_dir) if chunks_dir else \
        Path(os.environ.get("FOOTBALL_ANALYSIS_CHUNKS", "data/chunks"))
    chunks_path.mkdir(parents=True, exist_ok=True)
    cancel_flag = _cancel_flag(chunks_path)
    cancel_flag.unlink(missing_ok=True)

    calibration = options.get("calibration")
    if calibration is None:
        width, height = _probe_size(path)
        scale = min(1, 1280 / width, 960 / height)
        calibration = _auto_calibration(path, width, height, scale, pitch, offset)

    plan = plan_segments(start_ms, end_ms, resolved)
    tasks = []
    for index, (low, high) in enumerate(plan):
        chunk_file = chunks_path / f"chunk-{index}.json"
        valid = False
        if chunk_file.is_file():
            try:
                payload = json.loads(chunk_file.read_text(encoding="utf-8"))
                valid = (payload.get("fingerprint") == fingerprint
                         and payload.get("start_ms") == low
                         and payload.get("end_ms") == high)
            except Exception:
                valid = False
        if not valid:
            tasks.append({"index": index, "path": str(path), "options": options,
                          "calibration": calibration, "start_ms": low, "end_ms": high,
                          "overlap_ms": overlap_ms(), "chunks_dir": str(chunks_path),
                          "fingerprint": fingerprint})
    total = len(plan)
    done = 0
    results = []
    if tasks:
        with ProcessPoolExecutor(max_workers=min(resolved, len(tasks))) as pool:
            futures = {pool.submit(analyze_segment, task): task["index"]
                       for task in tasks}
            try:
                for future in as_completed(futures):
                    if check_cancelled():
                        cancel_flag.touch()
                        for pending in futures:
                            pending.cancel()
                        raise AnalysisCancelled()
                    results.append(future.result())
                    done += 1
                    report(0.15 + 0.8 * done / total,
                           f"Segment {done}/{total} analyzed")
            except BaseException:
                cancel_flag.touch()
                raise
            finally:
                cancel_flag.unlink(missing_ok=True)
    payloads = []
    for index in range(total):
        chunk_file = chunks_path / f"chunk-{index}.json"
        payload = json.loads(chunk_file.read_text(encoding="utf-8"))
        payloads.append(payload)
    frames, actors, votes, role_votes, ball_tracks = merge_chunks(payloads)
    if not frames:
        raise ValueError("No timestamped video frames could be decoded.")
    width, height = _probe_size(path)
    fitted = fit_calibration(calibration, width, height, pitch, offset) \
        if calibration else None
    candidates = [calibration] if fitted is None and calibration and calibration.get("image") else None
    timeline = compose_timeline(frames, actors, votes, role_votes, ball_tracks,
                                calibration=fitted, model_path=model_path, pitch=pitch,
                                teams=options.get("teams") or [
                                    {"id": "a", "name": "Team A", "color": "#101923"},
                                    {"id": "b", "name": "Team B", "color": "#f9d45f"}],
                                offset=offset,
                                duration_s=duration, sample_hz=sample,
                                width=width, height=height,
                                path=path, pipe_mode=False,
                                title=options.get("title") or path.stem,
                                landmark_candidates=candidates)
    for index in range(total):
        (chunks_path / f"chunk-{index}.json").unlink(missing_ok=True)
    return timeline


def _probe_size(path):
    import av

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                return 1920, 1080
            stream = container.streams.video[0]
            return stream.codec_context.width, stream.codec_context.height
    except Exception:
        return 1920, 1080


def analyze_auto(path, options, report=lambda *_: None, should_cancel=None,
                 chunks_dir=None):
    """Entry point used by the job worker: parallel for CPU, serial for GPU."""
    model_path = os.environ.get("FOOTBALL_YOLO_MODEL")
    resolved = worker_count(model_path)
    if resolved <= 1:
        return analysis.analyze(path, options, report, should_cancel)
    return analyze_parallel(path, options, report, should_cancel,
                            chunks_dir=chunks_dir, workers=resolved)
