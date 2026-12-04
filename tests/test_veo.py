"""Veo match resolution and streaming download boundaries."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.errors import AnalysisCancelled
from backend import veo


class FakeResponse:
    def __init__(self, payload=b"", headers=None):
        self.payload = io.BytesIO(payload)
        self.headers = headers or {}

    def read(self, size=-1):
        return self.payload.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class VeoUrlTests(unittest.TestCase):
    def test_accepts_match_urls_and_rejects_other_hosts(self):
        self.assertEqual(veo.match_id("https://app.veo.co/matches/20240720-match-abc/"),
                         "20240720-match-abc")
        self.assertEqual(veo.match_id("https://app.veo.co/matches/20240720-match-abc?x=1"),
                         "20240720-match-abc")
        for value in ("http://app.veo.co/matches/abc", "https://example.com/matches/abc",
                      "https://app.veo.co/club/abc", "https://app.veo.co/matches/"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    veo.match_id(value)


class VeoResolveTests(unittest.TestCase):
    def test_chooses_best_follow_cam_video(self):
        metadata = {"id": "match-abc", "title": "Home 2 - 0 Away", "duration": 5400}
        videos = [
            {"render_type": "panorama", "height": 2160, "width": 3840,
             "mime_type": "video/mp4", "url": "https://c.veocdn.com/pano.mp4"},
            {"render_type": "standard", "height": 720, "width": 1280,
             "mime_type": "video/mp4", "url": "https://c.veocdn.com/720.mp4"},
            {"render_type": "standard", "height": 1080, "width": 1920,
             "mime_type": "video/mp4", "url": "https://c.veocdn.com/1080.mp4"},
        ]

        def fake_json(url, _referer):
            return metadata if not url.endswith("/videos") else videos

        with patch.object(veo, "_json", side_effect=fake_json):
            result = veo.resolve("https://app.veo.co/matches/match-abc/")
        self.assertEqual(result["title"], "Home 2 - 0 Away")
        self.assertEqual(result["video"]["url"], "https://c.veocdn.com/1080.mp4")
        self.assertEqual(result["video"]["height"], 1080)

    def test_rejects_a_match_without_a_downloadable_video(self):
        with patch.object(veo, "_json", side_effect=[{"title": "Empty"}, []]):
            with self.assertRaises(veo.VeoError):
                veo.resolve("https://app.veo.co/matches/match-abc/")


class VeoDownloadTests(unittest.TestCase):
    def _resolve(self):
        return {"id": "match-abc", "title": "Match", "duration": 10.0,
                "video": {"url": "https://c.veocdn.com/video.mp4", "height": 1080,
                          "width": 1920, "mime_type": "video/mp4"}}

    def test_streams_to_target_and_reports_progress(self):
        seen = []
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "source.mp4"
            response = FakeResponse(b"x" * 1024, {"Content-Length": "1024",
                                                  "Content-Type": "video/mp4"})
            with patch.object(veo, "resolve", return_value=self._resolve()), \
                    patch.object(veo, "_open", return_value=response):
                result = veo.download("https://app.veo.co/matches/match-abc/", target,
                                      limit=4096, report=lambda p, m: seen.append((p, m)))
            self.assertEqual(target.read_bytes(), b"x" * 1024)
            self.assertEqual(result["size"], 1024)
            self.assertTrue(seen)
            self.assertEqual(seen[-1][0], 1.0)

    def test_rejects_a_recording_over_the_limit_without_leaving_a_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "source.mp4"
            response = FakeResponse(b"x" * 2048, {"Content-Length": "2048"})
            with patch.object(veo, "resolve", return_value=self._resolve()), \
                    patch.object(veo, "_open", return_value=response):
                with self.assertRaises(veo.VeoError):
                    veo.download("https://app.veo.co/matches/match-abc/", target, limit=1024)
            self.assertFalse(target.exists())
            self.assertFalse(target.with_name("source.mp4.part").exists())

    def test_cancellation_stops_the_download(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "source.mp4"
            response = FakeResponse(b"x" * 2048, {"Content-Length": "2048"})
            with patch.object(veo, "resolve", return_value=self._resolve()), \
                    patch.object(veo, "_open", return_value=response):
                with self.assertRaises(AnalysisCancelled):
                    veo.download("https://app.veo.co/matches/match-abc/", target,
                                 limit=4096, should_cancel=lambda: True)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
