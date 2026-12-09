"""LLM provider registry: DPAPI-protected keys, honest non-Windows degradation."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend.config import Settings
from backend.llm import Provider, ProviderError
from backend.llm_registry import ProviderEntry, ProviderRegistry, dpapi_protect


def make_settings(tmp: Path) -> Settings:
    return Settings.from_env(root=tmp, env={})


class ProviderRegistryWindowsTests(unittest.TestCase):
    def test_upsert_round_trip_encrypts_the_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            registry = ProviderRegistry(settings)
            entry = ProviderEntry(id="local", label="Local llama.cpp",
                                  base_url="http://127.0.0.1:8080/v1", model="llama-3.2-3b")
            stored = registry.upsert(entry, api_key="sk-test-123")
            self.assertTrue(stored.key_blob)
            loaded = registry.load()
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].base_url, "http://127.0.0.1:8080/v1")
            self.assertTrue(loaded[0].key_blob)
            resolved = registry.resolve(loaded[0])
            self.assertIsInstance(resolved, Provider)
            self.assertEqual(resolved.base_url, "http://127.0.0.1:8080/v1")
            self.assertEqual(resolved.api_key.get_secret_value(), "sk-test-123")

    def test_file_on_disk_never_contains_the_plaintext_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            registry = ProviderRegistry(settings)
            entry = ProviderEntry(id="nim", label="NVIDIA NIM",
                                  base_url="https://integrate.api.nvidia.com/v1")
            registry.upsert(entry, api_key="nvapi-secret-value")
            raw = registry.path.read_bytes()
            self.assertNotIn(b"nvapi-secret-value", raw)

    def test_update_replaces_the_key_and_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = ProviderRegistry(make_settings(Path(tmp)))
            entry = ProviderEntry(id="p1", label="One", base_url="http://127.0.0.1:8081/v1")
            registry.upsert(entry, api_key="first-key")
            updated = registry.upsert(
                ProviderEntry(id="p1", label="One renamed", base_url="http://127.0.0.1:8080/v1"),
                api_key="second-key")
            self.assertEqual(updated.label, "One renamed")
            loaded = registry.load()
            self.assertEqual(len(loaded), 1)
            self.assertEqual(registry.resolve(loaded[0]).api_key.get_secret_value(), "second-key")

    def test_upsert_without_key_keeps_an_existing_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = ProviderRegistry(make_settings(Path(tmp)))
            entry = ProviderEntry(id="p1", label="One", base_url="http://127.0.0.1:8081/v1")
            registry.upsert(entry, api_key="keep-me")
            registry.upsert(ProviderEntry(id="p1", label="One", base_url="http://127.0.0.1:8081/v1"))
            loaded = registry.load()
            self.assertEqual(registry.resolve(loaded[0]).api_key.get_secret_value(), "keep-me")

    def test_keyless_entry_resolves_to_an_empty_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = ProviderRegistry(make_settings(Path(tmp)))
            entry = ProviderEntry(id="local", label="Local", base_url="http://127.0.0.1:8080/v1")
            registry.upsert(entry)
            loaded = registry.load()
            self.assertIsNone(loaded[0].key_blob)
            resolved = registry.resolve(loaded[0])
            self.assertEqual(resolved.api_key.get_secret_value(), "")

    def test_delete_removes_the_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = ProviderRegistry(make_settings(Path(tmp)))
            entry = ProviderEntry(id="p1", label="One", base_url="http://127.0.0.1:8081/v1")
            registry.upsert(entry)
            self.assertTrue(registry.delete("p1"))
            self.assertEqual(registry.load(), [])
            self.assertFalse(registry.delete("p1"))

    def test_corrupt_file_loads_as_empty_and_is_renamed(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            settings.data_dir.mkdir(parents=True, exist_ok=True)
            path = ProviderRegistry(settings).path
            path.write_text("{not json", encoding="utf-8")
            registry = ProviderRegistry(settings)
            self.assertEqual(registry.load(), [])
            self.assertFalse(path.exists())
            self.assertTrue(path.with_suffix(path.suffix + ".bad").exists())

    def test_malformed_key_blob_raises_honest_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = ProviderRegistry(make_settings(Path(tmp)))
            entry = ProviderEntry(id="p1", label="One", base_url="http://127.0.0.1:8081/v1",
                                  key_blob="bm90LWRwYXBpLWJ5dGVz")
            with self.assertRaises(ProviderError) as ctx:
                registry.resolve(entry)
            self.assertIn("unreadable", str(ctx.exception))


class ProviderRegistryNonWindowsTests(unittest.TestCase):
    def test_non_windows_entries_persist_without_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = ProviderRegistry(make_settings(Path(tmp)))
            entry = ProviderEntry(id="nim", label="NVIDIA NIM",
                                  base_url="https://integrate.api.nvidia.com/v1")
            with mock.patch.object(sys, "platform", "linux"):
                stored = registry.upsert(entry, api_key="nvapi-secret")
            self.assertIsNone(stored.key_blob)
            self.assertEqual(stored.state, "needs_key")
            loaded = registry.load()
            self.assertEqual(loaded[0].state, "needs_key")
            with mock.patch.object(sys, "platform", "linux"):
                with self.assertRaises(ProviderError) as ctx:
                    registry.resolve(loaded[0])
            self.assertIn("Enter the API key", str(ctx.exception))
            self.assertNotIn(b"nvapi-secret", registry.path.read_bytes())


class DpapiSmokeTests(unittest.TestCase):
    def test_dpapi_round_trip_on_windows(self):
        try:
            blob = dpapi_protect(b"round-trip-secret")
        except OSError as exc:
            if sys.platform != "win32":
                self.skipTest(str(exc))
            raise
        from backend.llm_registry import dpapi_unprotect
        self.assertEqual(dpapi_unprotect(blob), b"round-trip-secret")

    def test_protected_blob_is_not_plaintext(self):
        try:
            blob = dpapi_protect(b"another-secret-value")
        except OSError as exc:
            if sys.platform != "win32":
                self.skipTest(str(exc))
            raise
        self.assertNotIn(b"another-secret-value", blob)
        self.assertGreater(len(blob), len(b"another-secret-value"))


if __name__ == "__main__":
    unittest.main()
