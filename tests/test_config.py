"""Settings are explicit, validated and isolated per application instance."""
import os
import tempfile
import unittest
from pathlib import Path

from backend.config import Settings


class SettingsTests(unittest.TestCase):
    def test_defaults_are_loopback_friendly_and_positive(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings.from_env(root=Path(directory), env={})
            self.assertEqual(settings.data_dir, Path(directory).resolve() / "data")
            self.assertGreater(settings.upload_limit, 0)
            self.assertGreater(settings.api_limit, 0)
            self.assertGreater(settings.storage_bytes, 0)
            self.assertGreater(settings.chunk_limit, 0)
            self.assertLessEqual(settings.chunk_limit, settings.upload_limit)
            self.assertEqual(settings.max_pending, 3)
            self.assertEqual(settings.provider_hosts, frozenset())

    def test_environment_overrides_are_parsed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = Settings.from_env(root=root, env={
                "FOOTBALL_DATA": str(root / "workspace"),
                "FOOTBALL_UPLOAD_BYTES": "1048576",
                "FOOTBALL_API_BYTES": "65536",
                "FOOTBALL_STORAGE_BYTES": "2097152",
                "FOOTBALL_CHUNK_BYTES": "524288",
                "FOOTBALL_MAX_PENDING": "1",
                "FOOTBALL_RETENTION_HOURS": "24",
                "FOOTBALL_PROVIDER_HOSTS": "llama.lan, 10.0.0.8",
            })
            self.assertEqual(settings.data_dir, (root / "workspace").resolve())
            self.assertEqual(settings.upload_limit, 1048576)
            self.assertEqual(settings.api_limit, 65536)
            self.assertEqual(settings.storage_bytes, 2097152)
            self.assertEqual(settings.chunk_limit, 524288)
            self.assertEqual(settings.max_pending, 1)
            self.assertEqual(settings.retention_hours, 24)
            self.assertEqual(settings.provider_hosts, frozenset({"llama.lan", "10.0.0.8"}))

    def test_invalid_numbers_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("FOOTBALL_UPLOAD_BYTES", "FOOTBALL_API_BYTES", "FOOTBALL_STORAGE_BYTES",
                         "FOOTBALL_CHUNK_BYTES", "FOOTBALL_MAX_PENDING", "FOOTBALL_RETENTION_HOURS"):
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):
                        Settings.from_env(root=root, env={name: "0"})
                    with self.assertRaises(ValueError):
                        Settings.from_env(root=root, env={name: "not-a-number"})

    def test_tls_certificate_and_key_are_required_together(self):
        with tempfile.TemporaryDirectory() as directory:
            cert = Path(directory) / "server.crt"
            key = Path(directory) / "server.key"
            cert.write_text("certificate")
            key.write_text("key")
            settings = Settings.from_env(root=Path(directory), env={
                "FOOTBALL_TLS_CERT": str(cert), "FOOTBALL_TLS_KEY": str(key)})
            self.assertEqual(settings.tls_cert, cert.resolve())
            self.assertEqual(settings.tls_key, key.resolve())
            with self.assertRaises(ValueError):
                Settings.from_env(root=Path(directory), env={"FOOTBALL_TLS_CERT": str(cert)})
            with self.assertRaises(ValueError):
                Settings.from_env(root=Path(directory), env={"FOOTBALL_TLS_KEY": str(key)})
            with self.assertRaises(ValueError):
                Settings.from_env(root=Path(directory), env={
                    "FOOTBALL_TLS_CERT": str(Path(directory) / "missing.crt"),
                    "FOOTBALL_TLS_KEY": str(key)})

    def test_airllm_provider_requires_a_model(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                Settings.from_env(root=Path(directory), env={
                    "FOOTBALL_LLM_PROVIDER": "airllm"})

    def test_airllm_provider_rejects_bad_compression(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                Settings.from_env(root=Path(directory), env={
                    "FOOTBALL_LLM_PROVIDER": "airllm",
                    "FOOTBALL_AIRLLM_MODEL": "Qwen/Qwen3-4B-Instruct",
                    "FOOTBALL_AIRLLM_COMPRESSION": "16bit"})

    def test_airllm_provider_accepts_valid_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings.from_env(root=Path(directory), env={
                "FOOTBALL_LLM_PROVIDER": "airllm",
                "FOOTBALL_AIRLLM_MODEL": "Qwen/Qwen3-4B-Instruct",
                "FOOTBALL_AIRLLM_COMPRESSION": "4bit",
                "FOOTBALL_AIRLLM_PREFETCHING": "true",
            })
            self.assertEqual(settings.llm_provider, "airllm")
            self.assertEqual(settings.airllm_model, "Qwen/Qwen3-4B-Instruct")
            self.assertEqual(settings.airllm_compression, "4bit")
            self.assertTrue(settings.airllm_prefetching)

    def test_airllm_shard_path_must_be_an_existing_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                Settings.from_env(root=Path(directory), env={
                    "FOOTBALL_LLM_PROVIDER": "airllm",
                    "FOOTBALL_AIRLLM_MODEL": "Qwen/Qwen3-4B-Instruct",
                    "FOOTBALL_AIRLLM_SHARD_PATH": str(Path(directory) / "missing-shards"),
                })

    def test_chunk_cannot_exceed_upload_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                Settings.from_env(root=Path(directory), env={
                    "FOOTBALL_UPLOAD_BYTES": "1024",
                    "FOOTBALL_CHUNK_BYTES": "2048",
                })


if __name__ == "__main__":
    unittest.main()
