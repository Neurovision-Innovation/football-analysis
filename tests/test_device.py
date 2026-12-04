"""Detector device selection and honest health labels."""
import os
import unittest
from unittest.mock import patch

from backend.analysis import detector_label, resolve_device

try:
    import torch
except ImportError:  # pragma: no cover - exercised in the CPU test environment
    torch = None


class DeviceTests(unittest.TestCase):
    def test_cpu_is_always_explicit(self):
        self.assertEqual(resolve_device("cpu"), "cpu")

    @unittest.skipIf(torch is None, "PyTorch is not installed")
    def test_auto_uses_cuda_only_when_available(self):
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(resolve_device("auto"), "cuda:0")
            self.assertEqual(resolve_device("cuda"), "cuda:0")
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), "cpu")

    @unittest.skipIf(torch is None, "PyTorch is not installed")
    def test_explicit_cuda_fails_loudly_without_a_device(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaises(ValueError):
                resolve_device("cuda:0")

    def test_health_label_never_claims_cuda_without_a_model(self):
        with patch.dict(os.environ, {"FOOTBALL_YOLO_MODEL": ""}, clear=False):
            self.assertEqual(detector_label(), "HOG")
        with patch.dict(os.environ, {"FOOTBALL_YOLO_MODEL": r"C:\models\yolo11n.pt",
                                     "FOOTBALL_YOLO_DEVICE": "cpu"}, clear=False):
            label = detector_label()
            self.assertIn("YOLO", label)
            self.assertIn("yolo11n.pt", label)
            self.assertIn("cpu", label)


if __name__ == "__main__":
    unittest.main()
