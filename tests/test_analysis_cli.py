"""CLI output handling independent of the decoder."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import analysis


class AnalysisCliTests(unittest.TestCase):
    def test_cli_creates_the_output_parent_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "clip.mp4"
            video.write_bytes(b"not decoded")
            output = root / "nested" / "reports" / "timeline.json"
            timeline = {"schema": "neurovision.football-timeline", "version": 2}
            with patch.object(analysis, "analyze", return_value=timeline), \
                    patch.object(sys, "argv", ["analysis", str(video), "-o", str(output)]):
                analysis.main()
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), timeline)


if __name__ == "__main__":
    unittest.main()
