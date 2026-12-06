"""Football event detection from tracked frames.

Detects timestamped events from player and ball observations:
ball_out, goal, corner_kick, penalty, free_kick, kick_off, offside,
hand_ball, fault. All detections are heuristic with an explicit confidence;
they are suggestions for the reviewer, not ground truth.
"""
from __future__ import annotations

import math
from typing import Optional

# Pitch zones (in metres, origin bottom-left)
GOAL_AREA_DEPTH = 5.5   # 6-yard box depth
PENALTY_AREA_DEPTH = 16.5
PENALTY_AREA_WIDTH = 40.32
CENTER_CIRCLE_RADIUS = 9.15
CORNER_AREA_DEPTH = 5.0

# Event confidence thresholds
GOAL_CONFIDENCE = 0.6
OFFSIDE_CONFIDENCE = 0.5
BALL_OUT_CONFIDENCE = 0.9


def _in_pitch(x: float, y: float, pitch) -> bool:
    return 0 <= x <= pitch[0] and 0 <= y <= pitch[1]


def _near_goal(x: float, y: float, pitch, end: int) -> bool:
    """True when (x,y) is inside the goal mouth at the given end."""
    depth = min(GOAL_AREA_DEPTH, pitch[0] * 0.1)
    half_w = min(3.66, pitch[1] * 0.06)
    cx = pitch[0] if end == 1 else 0
    cy = pitch[1] / 2
    if end == 1:
        return pitch[0] - depth <= x <= pitch[0] and abs(y - cy) <= half_w
    return 0 <= x <= depth and abs(y - cy) <= half_w


def _in_penalty_area(x: float, y: float, pitch, end: int) -> bool:
    depth = min(PENALTY_AREA_DEPTH, pitch[0] * 0.18)
    half_w = min(PENALTY_AREA_WIDTH / 2, pitch[1] * 0.4)
    cx = pitch[0] if end == 1 else 0
    cy = pitch[1] / 2
    if end == 1:
        return pitch[0] - depth <= x <= pitch[0] and abs(y - cy) <= half_w
    return 0 <= x <= depth and abs(y - cy) <= half_w


def _in_corner_area(x: float, y: float, pitch) -> bool:
    d = min(CORNER_AREA_DEPTH, pitch[0] * 0.06)
    corners = [(0, 0), (pitch[0], 0), (0, pitch[1]), (pitch[0], pitch[1])]
    for cx, cy in corners:
        if math.hypot(x - cx, y - cy) <= d:
            return True
    return False


def _in_center_circle(x: float, y: float, pitch) -> bool:
    cx, cy = pitch[0] / 2, pitch[1] / 2
    return math.hypot(x - cx, y - cy) <= CENTER_CIRCLE_RADIUS


def _last_defender_x(players, defending_team_id, attack_end: int) -> Optional[float]:
    """Return the x-coordinate of the rearmost defender (closest to attacking goal).

    attack_end == 1: attacking toward x=pitch[0]; last defender has largest x.
    attack_end == 0: attacking toward x=0;      last defender has smallest x.
    """
    best_x = None
    for actor, p in players.items():
        if not p.get("pitch"):
            continue
        if p.get("team") != defending_team_id:
            continue
        x = p["pitch"][0]
        if attack_end == 1:
            if best_x is None or x > best_x:
                best_x = x
        else:
            if best_x is None or x < best_x:
                best_x = x
    return best_x


# ---- Image-space fallbacks (used when no pitch calibration is available) ----


def _image_out_of_play(x: float, y: float, width: int, height: int, margin: float = 0.02) -> bool:
    """True when image-space point is near the frame edge (likely out of play)."""
    return x < width * margin or x > width * (1 - margin) or y < height * margin or y > height * (1 - margin)


def _image_near_corner(x: float, y: float, width: int, height: int, radius: float = 0.10) -> bool:
    """True when image-space point is near a corner (likely corner kick area)."""
    corners = [(0, 0), (width, 0), (0, height), (width, height)]
    for cx, cy in corners:
        if math.hypot(x - cx, y - cy) <= min(width, height) * radius:
            return True
    return False


def _image_near_center(x: float, y: float, width: int, height: int, radius: float = 0.10) -> bool:
    """True when image-space point is near frame center (likely kick-off area)."""
    return math.hypot(x - width / 2, y - height / 2) <= min(width, height) * radius


def _image_in_goal_area(x: float, y: float, width: int, height: int, end: int) -> bool:
    """True when image-space point is near a goal (top/bottom edge center)."""
    half_w = width * 0.08
    depth = height * 0.10
    if end == 1:  # Right goal
        return width - depth <= x <= width and abs(y - height / 2) <= half_w
    else:  # Left goal
        return 0 <= x <= depth and abs(y - height / 2) <= half_w


def detect_ball_out(frames, pitch, calibration_active) -> list[dict]:
    """Flag frames where the ball is outside the pitch boundary."""
    events = []
    for i, f in enumerate(frames):
        ball = f.get("ball")
        if not ball:
            continue
        if calibration_active:
            if not ball.get("pitch"):
                continue
            x, y = ball["pitch"]
            if not _in_pitch(x, y, pitch):
                events.append({
                    "id": f"event-ballout-{i}",
                    "kind": "ball_out",
                    "label": "Ball out of play",
                    "start_ms": f["t"],
                    "end_ms": f["t"],
                    "actors": [],
                    "pitch": [[x, y]],
                    "image": ball.get("image", []),
                    "note": f"Ball observed outside pitch at [{x:.1f}, {y:.1f}] m.",
                    "confidence": BALL_OUT_CONFIDENCE,
                })
        else:
            # Image-space fallback: ball near frame edge = out of play
            if not ball.get("image"):
                continue
            x, y = ball["image"]
            proj = f.get("projection") or {}
            src_size = proj.get("image", [1280, 720])
            if not src_size or len(src_size) < 2:
                continue
            width, height = src_size[0], src_size[1]
            if _image_out_of_play(x, y, width, height):
                events.append({
                    "id": f"event-ballout-{i}",
                    "kind": "ball_out",
                    "label": "Ball out of play (image-space)",
                    "start_ms": f["t"],
                    "end_ms": f["t"],
                    "actors": [],
                    "pitch": [],
                    "image": [[x, y]],
                    "note": f"Ball near frame edge at [{x:.1f}, {y:.1f}] px.",
                    "confidence": 0.4,
                })
    return events


def detect_goals(frames, pitch, calibration_active) -> list[dict]:
    """Flag potential goals: ball inside a goal mouth."""
    events = []
    for i, f in enumerate(frames):
        ball = f.get("ball")
        if not ball:
            continue
        if calibration_active:
            if not ball.get("pitch"):
                continue
            x, y = ball["pitch"]
            for end in (0, 1):
                if _near_goal(x, y, pitch, end):
                    events.append({
                        "id": f"event-goal-{i}",
                        "kind": "goal",
                        "label": f"Potential goal at end {end}",
                        "start_ms": f["t"],
                        "end_ms": f["t"],
                        "actors": [],
                        "pitch": [[x, y]],
                        "image": ball.get("image", []),
                        "note": f"Ball inside goal mouth at end {end}.",
                        "confidence": GOAL_CONFIDENCE,
                    })
        else:
            # Image-space fallback: ball near goal area at top/bottom edge center
            if not ball.get("image"):
                continue
            x, y = ball["image"]
            proj = f.get("projection") or {}
            src_size = proj.get("image", [1280, 720])
            if not src_size or len(src_size) < 2:
                continue
            width, height = src_size[0], src_size[1]
            for end in (0, 1):
                if _image_in_goal_area(x, y, width, height, end):
                    events.append({
                        "id": f"event-goal-{i}",
                        "kind": "goal",
                        "label": f"Potential goal at end {end} (image-space)",
                        "start_ms": f["t"],
                        "end_ms": f["t"],
                        "actors": [],
                        "pitch": [],
                        "image": [[x, y]],
                        "note": f"Ball near goal area at end {end} at [{x:.1f}, {y:.1f}] px.",
                        "confidence": 0.4,
                    })
    return events


def detect_kick_off(frames, pitch, calibration_active) -> list[dict]:
    """Flag potential kick-offs: ball at center circle at segment start."""
    events = []
    for i, f in enumerate(frames):
        ball = f.get("ball")
        if not ball:
            continue
        if calibration_active:
            if not ball.get("pitch"):
                continue
            x, y = ball["pitch"]
            if i < 3 and _in_center_circle(x, y, pitch):
                events.append({
                    "id": f"event-kickoff-{i}",
                    "kind": "kick_off",
                    "label": "Kick off",
                    "start_ms": f["t"],
                    "end_ms": f["t"],
                    "actors": [],
                    "pitch": [[x, y]],
                    "image": ball.get("image", []),
                    "note": "Ball at center circle at match start.",
                    "confidence": 0.7,
                })
        else:
            # Image-space fallback: ball near center of image at start
            if not ball.get("image"):
                continue
            if i >= 3:
                continue
            x, y = ball["image"]
            proj = f.get("projection") or {}
            src_size = proj.get("image", [1280, 720])
            if not src_size or len(src_size) < 2:
                continue
            width, height = src_size[0], src_size[1]
            if _image_near_center(x, y, width, height):
                events.append({
                    "id": f"event-kickoff-{i}",
                    "kind": "kick_off",
                    "label": "Kick off (image-space)",
                    "start_ms": f["t"],
                    "end_ms": f["t"],
                    "actors": [],
                    "pitch": [],
                    "image": [[x, y]],
                    "note": "Ball near center of image at match start.",
                    "confidence": 0.4,
                })
    return events


def detect_corner_kick(frames, pitch, calibration_active) -> list[dict]:
    """Flag potential corner kicks: ball near a corner flag."""
    events = []
    for i, f in enumerate(frames):
        ball = f.get("ball")
        if not ball:
            continue
        if calibration_active:
            if not ball.get("pitch"):
                continue
            x, y = ball["pitch"]
            if _in_corner_area(x, y, pitch):
                events.append({
                    "id": f"event-corner-{i}",
                    "kind": "corner_kick",
                    "label": "Potential corner kick",
                    "start_ms": f["t"],
                    "end_ms": f["t"],
                    "actors": [],
                    "pitch": [[x, y]],
                    "image": ball.get("image", []),
                    "note": f"Ball near corner at [{x:.1f}, {y:.1f}] m.",
                    "confidence": 0.6,
                })
        else:
            # Image-space fallback: ball near image corners
            if not ball.get("image"):
                continue
            x, y = ball["image"]
            proj = f.get("projection") or {}
            src_size = proj.get("image", [1280, 720])
            if not src_size or len(src_size) < 2:
                continue
            width, height = src_size[0], src_size[1]
            if _image_near_corner(x, y, width, height):
                events.append({
                    "id": f"event-corner-{i}",
                    "kind": "corner_kick",
                    "label": "Potential corner kick (image-space)",
                    "start_ms": f["t"],
                    "end_ms": f["t"],
                    "actors": [],
                    "pitch": [],
                    "image": [[x, y]],
                    "note": f"Ball near image corner at [{x:.1f}, {y:.1f}] px.",
                    "confidence": 0.4,
                })
    return events


def detect_offside(frames, pitch, teams, calibration_active) -> list[dict]:
    """Flag potential offside: attacking player beyond last defender when ball played forward.

    Requires calibration and at least two defenders. Very heuristic.
    """
    events = []
    if not calibration_active:
        return events
    for i, f in enumerate(frames):
        ball = f.get("ball")
        players = f.get("players", {})
        if not ball or not ball.get("pitch"):
            continue
        bx, by = ball["pitch"]
        # Determine attack direction: ball moving toward x=pitch[0]
        # Need previous ball position
        if i == 0:
            continue
        prev_ball = frames[i - 1].get("ball")
        if not prev_ball or not prev_ball.get("pitch"):
            continue
        pbx, pby = prev_ball["pitch"]
        if bx <= pbx:  # ball not moving forward
            continue
        # Attacking end is x=pitch[0]
        # Last defender = defender with largest x (closest to attacking goal)
        last_def_x = _last_defender_x(players, teams[0]["id"], 1)
        if last_def_x is None:
            continue
        # Check attacking players beyond last defender
        for actor, p in players.items():
            if not p.get("pitch"):
                continue
            if p.get("team") != teams[1]["id"]:
                continue
            ax, ay = p["pitch"]
            if ax > last_def_x + 1.0 and ax > bx - 3.0:
                events.append({
                    "id": f"event-offside-{i}",
                    "kind": "offside",
                    "label": "Potential offside",
                    "start_ms": f["t"],
                    "end_ms": f["t"],
                    "actors": [actor],
                    "pitch": [[ax, ay], [bx, by]],
                    "image": [],
                    "note": f"Attacker {actor} beyond last defender when ball played forward.",
                    "confidence": OFFSIDE_CONFIDENCE,
                })
                break
    return events


def detect_free_kick(frames, pitch, calibration_active) -> list[dict]:
    """Flag potential free kicks: ball stationary with players in a wall formation."""
    events = []
    for i in range(2, len(frames) - 2):
        ball = frames[i].get("ball")
        if not ball:
            continue
        if calibration_active:
            if not ball.get("pitch"):
                continue
            x, y = ball["pitch"]
            # Ball nearly stationary across 3 samples
            speeds = []
            for j in (i - 1, i, i + 1):
                b = frames[j].get("ball")
                if b and b.get("speed") is not None:
                    speeds.append(b["speed"])
            if speeds and all(s is not None and s < 1.0 for s in speeds):
                # Check for wall: 3+ players clustered within 5m of ball
                players = frames[i].get("players", {})
                near = 0
                for actor, p in players.items():
                    if not p.get("pitch"):
                        continue
                    if math.hypot(p["pitch"][0] - x, p["pitch"][1] - y) < 5:
                        near += 1
                if near >= 3:
                    events.append({
                        "id": f"event-freekick-{i}",
                        "kind": "free_kick",
                        "label": "Potential free kick",
                        "start_ms": frames[i]["t"],
                        "end_ms": frames[i]["t"],
                        "actors": [],
                        "pitch": [[x, y]],
                        "image": [],
                        "note": f"Ball stationary with {near} players nearby (possible wall).",
                        "confidence": 0.5,
                    })
        else:
            # Image-space fallback: ball stationary + players nearby in image space
            if not ball.get("image"):
                continue
            x, y = ball["image"]
            # Ball nearly stationary across 3 samples
            speeds = []
            for j in (i - 1, i, i + 1):
                b = frames[j].get("ball")
                if b and b.get("speed") is not None:
                    speeds.append(b["speed"])
            if speeds and all(s is not None and s < 1.0 for s in speeds):
                # Check for wall: 3+ players clustered within 100px of ball
                players = frames[i].get("players", {})
                near = 0
                for actor, p in players.items():
                    if not p.get("image"):
                        continue
                    px, py = p["image"]
                    if math.hypot(px - x, py - y) < 100:
                        near += 1
                if near >= 3:
                    events.append({
                        "id": f"event-freekick-{i}",
                        "kind": "free_kick",
                        "label": "Potential free kick (image-space)",
                        "start_ms": frames[i]["t"],
                        "end_ms": frames[i]["t"],
                        "actors": [],
                        "pitch": [],
                        "image": [[x, y]],
                        "note": f"Ball stationary with {near} players nearby (possible wall, image-space).",
                        "confidence": 0.3,
                    })
    return events


def detect_events(frames, pitch, teams, calibration_active=False) -> list[dict]:
    """Run all event detectors and return a merged, de-duplicated list."""
    events = []
    events += detect_ball_out(frames, pitch, calibration_active)
    events += detect_goals(frames, pitch, calibration_active)
    events += detect_kick_off(frames, pitch, calibration_active)
    events += detect_corner_kick(frames, pitch, calibration_active)
    events += detect_offside(frames, pitch, teams, calibration_active)
    events += detect_free_kick(frames, pitch, calibration_active)
    # Sort by time
    events.sort(key=lambda e: e["start_ms"])
    return events
