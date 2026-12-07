"""Pitch-line calibration helpers - multi-frame, multi-strategy version.

The helper attempts automatic pitch-line calibration on a video frame,
returning corners with explicit confidence. It never invents corners when
the pitch boundary is not visible.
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
                    if length > row[0] * 0.25:
                        row[1] = coords
                    row[2] = row[2] * 0.7 + angle * 0.3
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
    """Measure how much white-line support exists along each quad edge."""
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


def _preprocess(image: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Enhanced preprocessing: stronger line detection with morphology."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # White line mask - wider tolerance for varied lighting
    white = cv2.inRange(hsv, (0, 0, 90), (180, 100, 255))

    # Canny edges with lower thresholds for faint lines
    edges = cv2.Canny(gray, 30, 100)

    # Combine edges with white mask
    line_edges = cv2.bitwise_and(edges, cv2.bitwise_or(white, edges))

    # Morphological operations to connect broken line segments
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    line_edges = cv2.morphologyEx(line_edges, cv2.MORPH_CLOSE, kernel_h)
    line_edges = cv2.morphologyEx(line_edges, cv2.MORPH_CLOSE, kernel_v)

    return gray, line_edges, white


def _try_quadrilateral(lines, width, height, white) -> dict | None:
    """Try to form a quadrilateral from detected line groups."""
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
            if delta < 30:  # Need roughly perpendicular lines
                continue
            for ia in (0, 1):
                for ib in (0, 1):
                    quad = [
                        _intersection(rows_a[ia], rows_b[0]),
                        _intersection(rows_a[ia], rows_b[1]),
                        _intersection(rows_a[1 - ia], rows_b[1]),
                        _intersection(rows_a[1 - ia], rows_b[0]),
                    ]
                    if any(p is None for p in quad):
                        continue
                    corners = _order(np.array(quad))
                    area = cv2.contourArea(corners.astype(np.float32))
                    if area < width * height * 0.03:
                        continue
                    if not cv2.isContourConvex(corners.astype(np.float32)):
                        continue
                    support = _support(white, corners)
                    if support > 0.5:
                        candidates.append((support, area, corners))

    if not candidates:
        return None

    support, area, corners = max(candidates, key=lambda item: (item[0], item[1]))
    confidence = round(min(1.0, support * min(1.0, area / (width * height) * 2.5)), 2)
    warnings = []
    if support < .8:
        warnings.append("Pitch boundary support is partial; corners may need review.")
    if confidence < .6:
        warnings.append("Low confidence: use the frame where the full pitch is visible.")

    return {
        "method": "pitch-lines",
        "corners": [[round(float(v), 1) for v in point] for point in corners],
        "confidence": confidence,
        "warnings": warnings,
    }


def _try_calibration_on_arr(arr: np.ndarray, width: int, height: int,
                           conf_threshold: float) -> dict | None:
    """Run the full corner-detection pipeline on one scaled array."""
    scale_w = width / max(arr.shape[1], 1)
    scale_h = height / max(arr.shape[0], 1)
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV)

    # White line mask - wider tolerance for varied lighting
    white = cv2.inRange(hsv, (0, 0, 90), (180, 100, 255))

    # Try multiple Canny thresholds
    for low, high in ((40, 120), (30, 100), (20, 80), (15, 60)):
        edges = cv2.Canny(gray, low, high)
        line_edges = cv2.bitwise_and(edges, cv2.bitwise_or(white, edges))
        segments = _segments(line_edges, 1.0)
        if not segments:
            continue
        lines = _merge([(length, coords, angle)
                        for length, coords, angle in segments])
        min_len = max(30, min(width, height) * 0.08)
        lines = [row for row in lines if row[0] >= min_len]
        if len(lines) < 4:
            continue
        result = _try_quadrilateral(lines, width, height, white)
        if result and result["confidence"] >= conf_threshold:
            return result

    # Also try morphology-enhanced preprocessing on best effort
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    for low, high in ((40, 120), (30, 100), (20, 80)):
        edges = cv2.Canny(gray, low, high)
        line_edges = cv2.bitwise_and(edges, cv2.bitwise_or(white, edges))
        line_edges = cv2.morphologyEx(line_edges, cv2.MORPH_CLOSE, kernel_h)
        line_edges = cv2.morphologyEx(line_edges, cv2.MORPH_CLOSE, kernel_v)
        segments = _segments(line_edges, 1.0)
        if not segments:
            continue
        lines = _merge([(length, coords, angle)
                        for length, coords, angle in segments])
        min_len = max(25, min(width, height) * 0.06)
        lines = [row for row in lines if row[0] >= min_len]
        if len(lines) < 4:
            continue
        result = _try_quadrilateral(lines, width, height, white)
        if result and result["confidence"] >= conf_threshold * 0.8:
            return result

    return None


def suggest_corners(image: np.ndarray, pitch: Sequence[float] | None = None) -> dict:
    """Return pitch corners with an explicit confidence.

    Attempts calibration on the frame at multiple scales and with multiple
    preprocessing strategies before giving up.

    ``corners`` are in source image coordinates, ordered top-left, top-right,
    bottom-right, bottom-left as seen from the camera.
    """
    if image is None or not isinstance(image, np.ndarray) or image.ndim != 3 or image.size == 0:
        raise ValueError("A decoded video frame is required for pitch-line calibration.")

    height, width = image.shape[:2]

    # Try multiple scales: full res, then downscale if needed
    scales = [1.0]
    if max(width, height) > 1280:
        scales.append(1280 / max(width, height))
    if max(width, height) > 720:
        scales.append(720 / max(width, height))

    for scale in scales:
        scaled_w = round(width * scale)
        scaled_h = round(height * scale)
        if scaled_w < 320 or scaled_h < 240:
            continue
        arr = cv2.resize(image, (scaled_w, scaled_h)) if scale < 1 else image

        result = _try_calibration_on_arr(arr, width, height, conf_threshold=0.45)
        if result:
            result["warnings"] = result.get("warnings", [])
            if scale < 1:
                result["warnings"].insert(0,
                    "Calibrated from downscaled frame; corners are approximate.")
            return result

    return {"method": "none", "corners": None, "confidence": 0.0,
            "warnings": ["Pitch lines did not form a usable quadrilateral. "
                         "Try a frame with the full pitch visible, or mark corners manually."]}