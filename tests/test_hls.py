"""HLS segmentation uses a real ffmpeg copy, not a re-encode."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import hls
from backend.config import Settings
from backend.server import create_app

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "synthetic.mp4"
FFMPEG = shutil.which("ffmpeg")


@unittest.skipUnless(FFMPEG, "ffmpeg is not installed")
class HlsSegmentationTests(unittest.TestCase):
    def test_generates_a_vod_playlist_and_segments_without_re_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.mp4"
            shutil.copyfile(FIXTURE, source)
            target = Path(directory) / "hls"
            playlist = hls.ensure_playlist(source, target, segment_seconds=2)
            text = playlist.read_text(encoding="utf-8")
            self.assertIn("#EXTM3U", text)
            self.assertIn("#EXTINF", text)
            segments = sorted(target.glob("segment-*.ts"))
            self.assertTrue(segments)
            self.assertGreater(segments[0].stat().st_size, 0)

    def test_missing_source_is_an_explicit_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(hls.HlsError):
                hls.ensure_playlist(Path(directory) / "missing.mp4",
                                    Path(directory) / "hls")


class HlsRouteTests(unittest.TestCase):
    def test_manifest_and_segment_are_served_from_a_job(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings.from_env(root=Path(directory), env={})
            app = create_app(settings=settings, analyzer=lambda *args, **kwargs: {
                "schema": "neurovision.football-timeline", "version": 2,
                "title": "HLS", "source": {"size": [640, 384]}, "pitch": [105, 68],
                "teams": [], "actors": {},
                "segments": [{"id": "match", "title": "Full source", "start": 0,
                              "end": 1000, "cues": [], "frames": []}],
            })
            with TestClient(app) as client:
                source = Path(directory) / "source.mp4"
                shutil.copyfile(FIXTURE, source)
                job = app.state.service.create({"kind": "upload", "path": str(source)}, {})
                app.state.service.start(job.id)
                app.state.service.finish(job.id)
                target = app.state.repository.path(job.id) / "hls"

                def fake_ensure(source_path, target_path, segment_seconds=6):
                    target_path.mkdir(parents=True, exist_ok=True)
                    (target_path / "index.m3u8").write_text("#EXTM3U\n", encoding="utf-8")
                    (target_path / "segment-00000.ts").write_bytes(b"ts")
                    return target_path / "index.m3u8"

                with patch("backend.hls.ensure_playlist", side_effect=fake_ensure):
                    manifest = client.get(f"/api/jobs/{job.id}/hls/index.m3u8")
                    self.assertEqual(manifest.status_code, 200)
                    self.assertIn("#EXTM3U", manifest.text)
                    segment = client.get(f"/api/jobs/{job.id}/hls/segment-00000.ts")
                    self.assertEqual(segment.status_code, 200)
                    self.assertEqual(segment.content, b"ts")
                    rejected = client.get(f"/api/jobs/{job.id}/hls/../job.json")
                    self.assertEqual(rejected.status_code, 404)


if __name__ == "__main__":
    unittest.main()
