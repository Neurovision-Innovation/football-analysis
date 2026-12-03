"""Resumable, hash-verified upload sessions.

Bytes are appended at an explicit offset. A reloaded store compares the file
size with the recorded offset and can continue without re-sending bytes.
"""
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
import hashlib
import json
import re
import shutil
import time
from typing import Any
from uuid import uuid4

from .config import Settings
from .media import media_extension, safe_name
from .storage import atomic_json

IDENTIFIER = r"^[a-f0-9]{32}$"


class UploadError(Exception):
    status_code = 400


class UploadNotFound(UploadError):
    status_code = 404

    def __init__(self):
        super().__init__("Upload session not found.")


class UploadConflict(UploadError):
    status_code = 409

    def __init__(self, message: str, expected: int | None = None):
        super().__init__(message)
        self.expected = expected


class UploadTooLarge(UploadError):
    status_code = 413


@dataclass
class Upload:
    id: str
    filename: str
    extension: str
    expected_size: int
    received: int
    sha256: str
    created_at: float

    @classmethod
    def from_dict(cls, value: dict) -> "Upload":
        return cls(
            id=str(value["id"]),
            filename=safe_name(str(value["filename"])),
            extension=str(value["extension"]),
            expected_size=int(value["expected_size"]),
            received=int(value["received"]),
            sha256=str(value.get("sha256", hashlib.sha256(b"").hexdigest())),
            created_at=float(value.get("created_at", time.time())),
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "extension": self.extension,
            "expected_size": self.expected_size,
            "received": self.received,
            "sha256": self.sha256,
            "created_at": self.created_at,
        }

    @property
    def complete(self) -> bool:
        return self.received == self.expected_size


class UploadStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = settings.data_dir / "uploads"
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.hashes: dict[str, Any] = {}

    def _directory(self, identifier: str) -> Path:
        if not re.fullmatch(IDENTIFIER, str(identifier)):
            raise UploadNotFound()
        return self.root / identifier

    def _meta_path(self, identifier: str) -> Path:
        return self._directory(identifier) / "upload.json"

    def _source_path(self, upload: Upload) -> Path:
        return self._directory(upload.id) / ("source" + upload.extension)

    def status(self, identifier: str) -> Upload:
        path = self._meta_path(identifier)
        if not path.is_file():
            raise UploadNotFound()
        try:
            upload = Upload.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise UploadNotFound() from exc
        source = self._source_path(upload)
        size = source.stat().st_size if source.is_file() else 0
        if size > upload.expected_size:
            raise UploadConflict("Upload contains more bytes than declared.")
        upload.received = size
        return upload

    def _save(self, upload: Upload) -> None:
        atomic_json(self._meta_path(upload.id), upload.to_dict())

    def begin(self, filename: str, size: int) -> Upload:
        extension = media_extension(filename)
        try:
            size = int(size)
        except (TypeError, ValueError) as exc:
            raise ValueError("A numeric file size is required.") from exc
        if size <= 0:
            raise ValueError("The recording is empty.")
        if size > self.settings.upload_limit:
            raise UploadTooLarge("Recording exceeds the configured upload limit.")
        with self.lock:
            identifier = uuid4().hex
            directory = self.root / identifier
            directory.mkdir(parents=True)
            upload = Upload(identifier, safe_name(filename), extension, size, 0,
                            hashlib.sha256(b"").hexdigest(), time.time())
            self._source_path(upload).touch()
            self._save(upload)
            return upload

    def _hasher(self, upload: Upload):
        hasher = self.hashes.get(upload.id)
        if hasher is None:
            hasher = hashlib.sha256()
            source = self._source_path(upload)
            if source.is_file():
                with source.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        hasher.update(chunk)
            self.hashes[upload.id] = hasher
        return hasher

    def append(self, identifier: str, offset: int, chunk: bytes) -> Upload:
        if not chunk:
            raise UploadConflict("A non-empty chunk is required.")
        if len(chunk) > self.settings.chunk_limit:
            raise UploadTooLarge("Upload chunk exceeds the configured chunk limit.")
        with self.lock:
            upload = self.status(identifier)
            try:
                offset = int(offset)
            except (TypeError, ValueError) as exc:
                raise UploadConflict("Invalid chunk offset.", upload.received) from exc
            if offset != upload.received:
                raise UploadConflict(
                    f"Expected offset {upload.received}, received {offset}.", upload.received)
            if upload.received + len(chunk) > upload.expected_size:
                raise UploadTooLarge("Upload exceeds the declared file size.")
            hasher = self._hasher(upload)
            with self._source_path(upload).open("ab") as stream:
                stream.write(chunk)
            hasher.update(chunk)
            upload.received += len(chunk)
            upload.sha256 = hasher.hexdigest()
            self._save(upload)
            return upload

    def complete(self, identifier: str, options: dict | None = None) -> tuple[Upload, Path]:
        with self.lock:
            upload = self.status(identifier)
            if not upload.complete:
                raise UploadConflict(
                    f"Upload is incomplete: {upload.received} of {upload.expected_size} bytes.",
                    upload.received)
            hasher = self._hasher(upload)
            upload.sha256 = hasher.hexdigest()
            self._save(upload)
            return upload, self._source_path(upload)

    def discard(self, identifier: str) -> None:
        with self.lock:
            directory = self._directory(identifier)
            if not directory.is_dir():
                raise UploadNotFound()
            self.hashes.pop(identifier, None)
            shutil.rmtree(directory, ignore_errors=True)

    def recover(self) -> dict[str, int]:
        """Keep resumable sessions and drop unusable directories."""
        kept = removed = 0
        with self.lock:
            for directory in list(self.root.iterdir()):
                if not directory.is_dir():
                    continue
                try:
                    self.status(directory.name)
                    kept += 1
                except UploadError:
                    shutil.rmtree(directory, ignore_errors=True)
                    removed += 1
            return {"kept": kept, "removed": removed}

    def cleanup(self, max_age_seconds: float, now: float | None = None) -> list[str]:
        cutoff = (time.time() if now is None else float(now)) - float(max_age_seconds)
        removed = []
        with self.lock:
            for directory in list(self.root.iterdir()):
                if not directory.is_dir():
                    continue
                try:
                    upload = self.status(directory.name)
                except UploadError:
                    shutil.rmtree(directory, ignore_errors=True)
                    removed.append(directory.name)
                    continue
                if upload.created_at < cutoff:
                    self.hashes.pop(upload.id, None)
                    shutil.rmtree(directory, ignore_errors=True)
                    removed.append(upload.id)
        return removed
