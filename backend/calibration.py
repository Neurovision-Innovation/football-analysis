"""Pitch-line calibration helpers.

The helper is deterministic and reports confidence. It never invents corners
when the pitch boundary is not visible; the caller can decide how to proceed.
"""
from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np


def _segments(edges: np.ndarray, scale: float) -> list[tuple[float, np.ndarray]]:
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    raw = detector.detect(edges)[0]
    result = []
    if raw is None:
        return result
    for line in raw[:, 0]:
        x1, y1, x2, y2 = (float(value) / scale for value in line)
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 8:
            continue
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180
        result.append((length, np.array([x1, y1, x2, y2], dtype=float), angle))
    return result


def _merge(segments) -> list[tuple[float, np.ndarray]]:
    """Merge near-collinear segments, keeping total support per representative line."""
    merged: list[list] = []
    for length, coords, angle in sorted(segments, key=lambda item: item[0], reverse=True):
        for row in merged:
            delta = abs((row[2] - angle + 90) % 180 - 90)
            if delta <= 8:
                mid = coords[:2]
                d = _line_distance(row[1], mid)
                if d <= 10:
                    row[0] += length
                    if length > row[0] * .25:
                        row[1] = coords
                    row[2] = row[2] * .7 + angle * .3
                    break
        else:
            merged.append([length, coords, angle])
    return [(row[0], row[1]) for row in merged]


def _line_distance(line: np.ndarray, point: np.ndarray) -> float:
    x1, y1, x2, y2 = line
    px, py = point
    dx, dy = x2 - x1, y2 - y1
    norm = math.hypot(dx, dy) or 1.0
    return abs((px - x1) * dy - (py - y1) * dx) / norm


def _intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    x1, y1, x2, y2 = a
    x3, y3, x4, y4 = b
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return np.array([px, py], dtype=float)


def _order(corners: np.ndarray) -> np.ndarray:
    cx, cy = corners.mean(axis=0)
    ordered = sorted(corners, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    return np.asarray(ordered, dtype=float)


def _support(mask: np.ndarray, corners: np.ndarray) -> float:
    scores = []
    for index in range(4):
        a = corners[index]
        b = corners[(index + 1) % 4]
        hits = total = 0
        for step in np.linspace(0, 1, 24):
            x, y = a + (b - a) * step
            if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]):
                continue
            total += 1
            x0, y0 = int(x), int(y)
            patch = mask[max(0, y0 - 2):y0 + 3, max(0, x0 - 2):x0 + 3]
            if patch.any():
                hits += 1
        if total < 12:
            return 0.0
        scores.append(hits / total)
    return float(np.mean(scores))


def suggest_corners(image: np.ndarray, pitch: Sequence[float] | None = None) -> dict:
    """Return pitch corners with an explicit confidence.

    ``corners`` are in source image coordinates, ordered top-left, top-right,
    bottom-right, bottom-left as seen from the camera.
    """
    if image is None or not isinstance(image, np.ndarray) or image.ndim != 3 or image.size == 0:
        raise ValueError("A decoded video frame is required for pitch-line calibration.")

    height, width = image.shape[:2]
    scale = min(1.0, 960 / max(width, 1), 720 / max(height, 1))
    scaled = cv2.resize(image, (round(width * scale), round(height * scale))) if scale < 1 else image
    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(scaled, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 110), (180, 90, 255))
    edges = cv2.Canny(gray, 40, 120)
    line_edges = cv2.bitwise_and(edges, cv2.bitwise_or(white, edges))

    segments = _segments(line_edges, scale)
    if not segments:
        return {"method": "none", "corners": None, "confidence": 0.0,
                "warnings": ["No pitch lines were visible in this frame."]}

    lines = _merge([(length, coords, angle) for length, coords, angle in segments])
    lines = [row for row in lines if row[0] >= max(60, min(width, height) * .18)]
    if len(lines) < 4:
        return {"method": "none", "corners": None, "confidence": 0.0,
                "warnings": ["At least four long pitch lines are required for calibration."]}

    groups: list[tuple[float, list[np.ndarray]]] = []
    for length, coords in lines:
        angle = math.degrees(math.atan2(coords[3] - coords[1], coords[2] - coords[0])) % 180
        for row in groups:
            delta = abs((row[0] - angle + 90) % 180 - 90)
            if delta <= 10:
                row[1].append(coords)
                break
        else:
            groups.append((angle, [coords]))

    candidates = []
    for angle_a, rows_a in groups:
        if len(rows_a) < 2:
            continue
        for angle_b, rows_b in groups:
            if len(rows_b) < 2 or angle_b <= angle_a:
                continue
            delta = abs((angle_a - angle_b + 90) % 180 - 90)
            if delta < 35:
                continue
            for ia in (0, 1):
                for ib in (0, 1):
                    quad = [
                        _intersection(rows_a[ia], rows_b[0]),
                        _intersection(rows_a[ia], rows_b[1]),
                        _intersection(rows_a[1 - ia], rows_b[1]),
                        _intersection(rows_a[1 - ia], rows_b[0]),
                    ]
                    if any(point is None for point in quad):
                        continue
                    corners = _order(np.array(quad))
                    area = cv2.contourArea(corners.astype(np.float32))
                    if area < width * height * .04:
                        continue
                    if not cv2.isContourConvex(corners.astype(np.float32)):
                        continue
                    support = _support(white, corners)
                    candidates.append((support, area, corners))

    if not candidates:
        return {"method": "none", "corners": None, "confidence": 0.0,
                "warnings": ["Pitch lines did not form a usable quadrilateral."]}

    support, area, corners = max(candidates, key=lambda item: (item[0], item[1]))
    confidence = round(min(1.0, support * min(1.0, area / (width * height) * 2.5)), 2)
    warnings = []
    if support < .8:
        warnings.append("Pitch boundary support is partial; corners may need review.")
    if confidence < .6:
        warnings.append("Low confidence: use the frame where the full pitch is visible.")
    return {
        "method": "pitch-lines",
        "corners": [[round(float(value), 1) for value in point] for point in corners],
        "confidence": confidence,
        "warnings": warnings,
    }
