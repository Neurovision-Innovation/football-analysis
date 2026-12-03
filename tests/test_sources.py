"""A sampled fingerprint detects a wrong source without reading a full match."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from backend.sources import SAMPLE_BYTES, sampled_fingerprint


class FingerprintTests(unittest.TestCase):
    def test_small_file_hashes_the_whole_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mp4"
            path.write_bytes(b"0123456789")
            value = sampled_fingerprint(path)
            self.assertEqual(value["algorithm"], "sha256-sampled-v1")
            self.assertEqual(value["size"], 10)
            self.assertEqual(value["sample_bytes"], 10)
            self.assertEqual(value["offsets"], [0])
            header = b"sha256-sampled-v1\n10\n0\n10\n"
            self.assertEqual(value["digest"], hashlib.sha256(header + b"0123456789").hexdigest())

    def test_large_file_samples_head_middle_and_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "match.mp4"
            size = SAMPLE_BYTES * 4 + 17
            path.write_bytes(bytes((index * 7) % 251 for index in range(size)))
            value = sampled_fingerprint(path)
            self.assertEqual(value["size"], size)
            self.assertEqual(value["sample_bytes"], SAMPLE_BYTES)
            self.assertEqual(value["offsets"], [0, (size - SAMPLE_BYTES) // 2, size - SAMPLE_BYTES])
            self.assertRegex(value["digest"], r"^[a-f0-9]{64}$")

    def test_same_size_with_a_different_middle_byte_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            one = Path(directory) / "one.mp4"
            two = Path(directory) / "two.mp4"
            size = SAMPLE_BYTES * 4
            data = bytearray(size)
            one.write_bytes(data)
            data[size // 2] = 1
            two.write_bytes(data)
            self.assertEqual(one.stat().st_size, two.stat().st_size)
            self.assertNotEqual(sampled_fingerprint(one)["digest"],
                                sampled_fingerprint(two)["digest"])

    def test_missing_file_fails_loudly(self):
        with self.assertRaises(OSError):
            sampled_fingerprint(Path("missing.mp4"))


if __name__ == "__main__":
    unittest.main()
