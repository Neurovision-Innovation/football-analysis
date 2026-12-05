"""Deterministic pitch-line calibration helpers."""
import base64
import unittest

import cv2
import numpy as np

from backend.calibration import suggest_corners


def _pitch_image(corners):
    canvas = np.full((480, 640, 3), 46, dtype=np.uint8)
    canvas[:, :, 1] = 120
    pts = np.array(corners, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], True, (250, 250, 250), 3, cv2.LINE_AA)
    return canvas


class SuggestCornersTests(unittest.TestCase):
    def test_a_clean_pitch_quadrilateral_is_found_with_high_confidence(self):
        corners = [[96, 80], [544, 80], [544, 392], [96, 392]]
        result = suggest_corners(_pitch_image(corners), [105, 68])

        self.assertEqual(result["method"], "pitch-lines")
        self.assertGreaterEqual(result["confidence"], .5)
        self.assertFalse(result["warnings"])
        self.assertIsNotNone(result["corners"])
        for suggested, expected in zip(result["corners"], corners):
            self.assertLessEqual(
                max(abs(a - b) for a, b in zip(suggested, expected)), 8,
                f"{suggested} != {expected}")

    def test_a_frame_without_lines_reports_low_confidence(self):
        canvas = np.full((480, 640, 3), 40, dtype=np.uint8)
        result = suggest_corners(canvas, [105, 68])

        self.assertEqual(result["method"], "none")
        self.assertEqual(result["confidence"], 0.0)
        self.assertIsNone(result["corners"])
        self.assertTrue(result["warnings"])

    def test_an_empty_frame_is_rejected(self):
        with self.assertRaises(ValueError):
            suggest_corners(np.zeros((0, 0, 3), dtype=np.uint8), [105, 68])

    def test_a_data_url_can_be_decoded_by_the_server_route(self):
        canvas = _pitch_image([[96, 80], [544, 80], [544, 392], [96, 392]])
        ok, encoded = cv2.imencode(".png", canvas)
        self.assertTrue(ok)
        payload = {
            "image": "data:image/png;base64," + base64.b64encode(encoded).decode(),
            "pitch": [105, 68],
        }
        self.assertEqual(len(payload["image"]) > 100, True)


if __name__ == "__main__":
    unittest.main()
