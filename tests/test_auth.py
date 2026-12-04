"""Optional HTTP Basic authentication for a shared or LAN deployment."""
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.server import create_app


def analyzer(*_args, **_kwargs):
    return {
        "schema": "neurovision.football-timeline", "version": 2,
        "title": "auth", "source": {"size": [640, 384]}, "pitch": [105, 68],
        "teams": [], "actors": {},
        "segments": [{"id": "match", "title": "Full source", "start": 0,
                      "end": 1000, "cues": [], "frames": []}],
    }


class AuthenticationTests(unittest.TestCase):
    def test_health_stays_public_but_api_requires_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings.from_env(root=Path(directory), env={
                "FOOTBALL_AUTH_USER": "coach",
                "FOOTBALL_AUTH_PASSWORD": "correct-horse",
            })
            app = create_app(settings=settings, analyzer=analyzer)
            with TestClient(app) as client:
                self.assertEqual(client.get("/api/health").status_code, 200)
                denied = client.get("/api/jobs")
                self.assertEqual(denied.status_code, 401)
                self.assertIn("Basic", denied.headers["www-authenticate"])
                self.assertEqual(client.get("/api/jobs", auth=("coach", "wrong")).status_code, 401)
                self.assertEqual(client.get("/api/jobs", auth=("coach", "correct-horse")).status_code, 200)

    def test_half_configured_auth_fails_loudly(self):
        with self.assertRaises(ValueError):
            Settings.from_env(env={"FOOTBALL_AUTH_USER": "coach"})
        with self.assertRaises(ValueError):
            Settings.from_env(env={"FOOTBALL_AUTH_PASSWORD": "correct-horse"})
        with self.assertRaises(ValueError):
            Settings.from_env(env={"FOOTBALL_AUTH_USER": "coach",
                                   "FOOTBALL_AUTH_PASSWORD": "short"})

    def test_default_local_mode_remains_open(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings.from_env(root=Path(directory), env={})
            app = create_app(settings=settings, analyzer=analyzer)
            with TestClient(app) as client:
                self.assertEqual(client.get("/api/jobs").status_code, 200)


if __name__ == "__main__":
    unittest.main()
