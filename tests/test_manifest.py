"""Release manifest: provenance, permissions, digests and redaction."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from backend.config import Settings
from tools.build_manifest import build_manifest, write_manifest


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


class ManifestTests(unittest.TestCase):
    def workspace(self, directory):
        root = Path(directory)
        (root / "backend").mkdir()
        (root / "backend" / "server.py").write_text("print('server')\n", encoding="utf-8")
        fixtures = root / "tests" / "fixtures"
        fixtures.mkdir(parents=True)
        media = b"not-real-footage"
        (fixtures / "synthetic.mp4").write_bytes(media)
        timeline = {
            "schema": "neurovision.football-timeline",
            "version": 2,
            "title": "Synthetic fixture",
            "source": {
                "sha256": digest(media),
                "size": [640, 360],
                "fingerprint": {
                    "algorithm": "sha256-sampled-v1",
                    "digest": "b" * 64,
                    "size": len(media),
                    "sample_bytes": len(media),
                    "offsets": [0],
                },
            },
            "pitch": [105, 68],
            "teams": [],
            "actors": {},
            "segments": [],
        }
        (fixtures / "synthetic.json").write_text(json.dumps(timeline), encoding="utf-8")
        return root, media

    def test_manifest_records_source_media_timeline_and_model_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root, media = self.workspace(directory)
            weights = root / "weights" / "model.pt"
            weights.parent.mkdir()
            weights.write_bytes(b"weights")
            settings = Settings(root=root, data_dir=root / "data")

            manifest = build_manifest(
                root,
                settings=settings,
                media_metadata={
                    "tests/fixtures/synthetic.mp4": {
                        "permission": {"state": "authorized", "basis": "written consent"},
                        "license": "CC-BY-4.0",
                    }
                },
                models=[{"path": "weights/model.pt", "license": "Apache-2.0"}],
                env={},
            )

            self.assertEqual(manifest["schema"], "neurovision.release-manifest")
            self.assertEqual(manifest["version"], 1)
            files = {entry["path"]: entry for entry in manifest["source"]["files"]}
            self.assertEqual(files["backend/server.py"]["sha256"],
                             digest((root / "backend" / "server.py").read_bytes()))
            media_entry = manifest["media"][0]
            self.assertEqual(media_entry["path"], "tests/fixtures/synthetic.mp4")
            self.assertEqual(media_entry["sha256"], digest(media))
            self.assertEqual(media_entry["permission"]["state"], "authorized")
            self.assertEqual(media_entry["timelines"], ["tests/fixtures/synthetic.json"])
            timeline_entry = manifest["timelines"][0]
            self.assertEqual(timeline_entry["version"], 2)
            self.assertEqual(timeline_entry["source"]["sha256"], digest(media))
            self.assertEqual(timeline_entry["source"]["fingerprint"]["digest"], "b" * 64)
            self.assertEqual(timeline_entry["identity"]["state"], "present")
            model = manifest["models"][0]
            self.assertTrue(model["available"])
            self.assertEqual(model["sha256"], digest(b"weights"))
            self.assertEqual(model["license"], "Apache-2.0")
            self.assertEqual(manifest["configuration"]["max_pending"], 3)

    def test_missing_footage_permission_and_model_license_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _ = self.workspace(directory)
            manifest = build_manifest(
                root,
                settings=Settings(root=root, data_dir=root / "data"),
                models=[{"path": "weights/missing.pt"}],
                env={},
            )
            permission = manifest["media"][0]["permission"]
            self.assertEqual(permission["state"], "missing")
            self.assertIn("No footage permission", permission["basis"])
            self.assertIn("Footage permission is missing", " ".join(manifest["limitations"]))
            model = manifest["models"][0]
            self.assertFalse(model["available"])
            self.assertEqual(model["license"]["state"], "missing")
            self.assertIn("Model license is missing", " ".join(manifest["limitations"]))

    def test_manifest_never_serializes_secret_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _ = self.workspace(directory)
            manifest = build_manifest(
                root,
                settings=Settings(root=root, data_dir=root / "data"),
                media_metadata={
                    "tests/fixtures/synthetic.mp4": {
                        "permission": "authorized",
                        "license": "internal",
                        "api_key": "super-secret",
                    }
                },
                models=[],
                extra={"provider": {"authorization": "super-secret", "base_url": "https://example.test"}},
                env={},
            )
            serialized = json.dumps(manifest)
            self.assertNotIn("super-secret", serialized)
            self.assertIn("[redacted]", serialized)

    def test_write_manifest_creates_parent_and_valid_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _ = self.workspace(directory)
            manifest = build_manifest(
                root,
                settings=Settings(root=root, data_dir=root / "data"),
                models=[],
                env={},
            )
            output = root / "reports" / "manifest.json"
            write_manifest(output, manifest)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["schema"],
                             "neurovision.release-manifest")


if __name__ == "__main__":
    unittest.main()
