"""Resumable upload sessions survive a store reload and reject bad ranges."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from backend.config import Settings
from backend.uploads import (UploadConflict, UploadNotFound, UploadStore,
                             UploadTooLarge)


def store_for(directory: str, **env) -> UploadStore:
    settings = Settings.from_env(root=Path(directory), env={
        "FOOTBALL_UPLOAD_BYTES": "1048576",
        "FOOTBALL_CHUNK_BYTES": "1024",
        **env,
    })
    return UploadStore(settings)


class UploadStoreTests(unittest.TestCase):
    def test_partial_upload_resumes_after_store_reload_and_verifies_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            store = store_for(directory)
            upload = store.begin("match.mp4", 10)
            store.append(upload.id, 0, b"hello")
            resumed = store_for(directory)
            self.assertEqual(resumed.status(upload.id).received, 5)
            resumed.append(upload.id, 5, b"world")
            completed, path = resumed.complete(upload.id, {"offset": 0})
            self.assertEqual(path.read_bytes(), b"helloworld")
            self.assertEqual(completed.sha256, hashlib.sha256(b"helloworld").hexdigest())
            self.assertEqual(completed.expected_size, 10)
            resumed.discard(upload.id)
            self.assertFalse(path.exists())

    def test_wrong_offset_is_a_conflict_with_the_expected_offset(self):
        with tempfile.TemporaryDirectory() as directory:
            store = store_for(directory)
            upload = store.begin("match.mp4", 8)
            store.append(upload.id, 0, b"abcd")
            with self.assertRaises(UploadConflict) as caught:
                store.append(upload.id, 0, b"abcd")
            self.assertEqual(caught.exception.expected, 4)

    def test_oversize_file_chunk_and_incomplete_session_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            store = store_for(directory)
            with self.assertRaises(UploadTooLarge):
                store.begin("match.mp4", 2 * 1024 * 1024)
            with self.assertRaises(ValueError):
                store.begin("notes.txt", 10)
            upload = store.begin("match.mp4", 10)
            with self.assertRaises(UploadTooLarge):
                store.append(upload.id, 0, b"x" * 1025)
            store.append(upload.id, 0, b"abc")
            with self.assertRaises(UploadConflict):
                store.complete(upload.id, {})

    def test_abort_removes_bytes_and_status_is_not_found(self):
        with tempfile.TemporaryDirectory() as directory:
            store = store_for(directory)
            upload = store.begin("match.mp4", 4)
            store.append(upload.id, 0, b"abcd")
            store.discard(upload.id)
            with self.assertRaises(UploadNotFound):
                store.status(upload.id)
            self.assertEqual(list(store.root.iterdir()), [])

    def test_unknown_identifier_is_not_found(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(UploadNotFound):
                store_for(directory).status("a" * 32)

    def test_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(UploadNotFound):
                store_for(directory).status("../secret")

    def test_cleanup_removes_expired_sessions_only(self):
        with tempfile.TemporaryDirectory() as directory:
            store = store_for(directory)
            expired = store.begin("old.mp4", 4)
            active = store.begin("new.mp4", 4)
            raw = store.status(expired.id)
            raw.created_at -= 7200
            store._save(raw)
            removed = store.cleanup(3600)
            self.assertEqual(removed, [expired.id])
            self.assertFalse(store._directory(expired.id).exists())
            self.assertTrue(store._directory(active.id).exists())


if __name__ == "__main__":
    unittest.main()
