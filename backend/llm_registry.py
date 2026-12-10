"""Persistent LLM provider registry.

Providers are user-configured endpoints (local llama.cpp, NVIDIA NIM,
OpenRouter, any OpenAI-compatible service). The registry persists their
base URLs, models and priority in ``<data_dir>/llm-providers.json``. API
keys are protected with the Windows DPAPI user scope and stored as base64
blobs; on other platforms keys are never persisted and the entry is marked
``needs_key`` so the server can report the honest limitation.
"""
from __future__ import annotations

import base64
import ctypes
import json
import sys
from pathlib import Path
from threading import RLock

from pydantic import BaseModel, Field

from .config import Settings
from .llm import Provider, ProviderError
from .storage import atomic_json

CRYPTPROTECT_UI_FORBIDDEN = 0x1

_NEEDS_KEY = "needs_key"


class ProviderEntry(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=80)
    base_url: str = Field(min_length=8, max_length=400)
    model: str = Field(default="", max_length=240)
    enabled: bool = True
    priority: int = 100
    key_blob: str | None = None
    state: str = "new"
    last_error: str = ""
    checked_at: float = 0.0


def _dpapi_available() -> bool:
    return sys.platform == "win32"


if _dpapi_available():
    class _DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", ctypes.c_ulong),
                    ("pbData", ctypes.POINTER(ctypes.c_char))]

    _crypt32 = ctypes.windll.crypt32
    _kernel32 = ctypes.windll.kernel32
    _crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB), ctypes.c_wchar_p,
        ctypes.POINTER(_DATA_BLOB), ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_ulong, ctypes.POINTER(_DATA_BLOB)]
    _crypt32.CryptProtectData.restype = ctypes.c_int
    _crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB), ctypes.POINTER(ctypes.c_wchar_p),
        ctypes.POINTER(_DATA_BLOB), ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_ulong, ctypes.POINTER(_DATA_BLOB)]
    _crypt32.CryptUnprotectData.restype = ctypes.c_int


def _blob(data: bytes) -> "_DATA_BLOB":
    buffer = ctypes.create_string_buffer(data, len(data))
    return _DATA_BLOB(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char)))


def dpapi_protect(data: bytes) -> bytes:
    """Protect ``data`` with the DPAPI user scope (Windows only)."""
    if not _dpapi_available():
        raise OSError("DPAPI is only available on Windows.")
    in_blob = _blob(data)
    out_blob = _DATA_BLOB()
    if not _crypt32.CryptProtectData(
            ctypes.byref(in_blob), "Neurovision Football Studio", None, None,
            None, CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out_blob)):
        raise OSError("CryptProtectData failed.")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        _kernel32.LocalFree(out_blob.pbData)


def dpapi_unprotect(data: bytes) -> bytes:
    """Reveal a ``dpapi_protect`` blob (Windows only)."""
    if not _dpapi_available():
        raise OSError("DPAPI is only available on Windows.")
    in_blob = _blob(data)
    out_blob = _DATA_BLOB()
    description = ctypes.c_wchar_p()
    if not _crypt32.CryptUnprotectData(
            ctypes.byref(in_blob), ctypes.byref(description), None, None,
            None, CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out_blob)):
        raise OSError("CryptUnprotectData failed.")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        _kernel32.LocalFree(out_blob.pbData)
        _kernel32.LocalFree(description)


class ProviderRegistry:
    """Load, persist and resolve configured LLM providers."""

    def __init__(self, settings: Settings):
        self._dir = settings.data_dir
        # Read-modify-write cycles (upsert, replace_state, delete) need one
        # lock per registry: FastAPI serves these sync endpoints on a
        # threadpool, exactly the race the job store once had.
        self._lock = RLock()

    @property
    def path(self) -> Path:
        return self._dir / "llm-providers.json"

    def load(self) -> list[ProviderEntry]:
        # Always read from disk: the server, the launcher and tests may all
        # hold registry instances, and a cached copy hides their writes.
        return self._read()

    def _read(self) -> list[ProviderEntry]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._quarantine()
            return []
        rows = raw.get("providers") if isinstance(raw, dict) else None
        if not isinstance(rows, list):
            self._quarantine()
            return []
        entries: list[ProviderEntry] = []
        for row in rows:
            try:
                entries.append(ProviderEntry.model_validate(row))
            except ValueError:
                continue
        return entries

    def _quarantine(self) -> None:
        bad = self.path.with_suffix(self.path.suffix + ".bad")
        print(f"llm registry: unreadable {self.path.name}, moved to {bad.name}",
              file=sys.stderr, flush=True)
        try:
            self.path.replace(bad)
        except OSError:
            pass

    def _write(self, entries: list[ProviderEntry]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        atomic_json(self.path, {"schema": "neurovision.llm-providers", "version": 1,
                                "providers": [entry.model_dump() for entry in entries]})

    def upsert(self, entry: ProviderEntry, api_key: str | None = None) -> ProviderEntry:
        """Insert or update ``entry``; a non-empty ``api_key`` is stored protected."""
        with self._lock:
            stored = entry.model_copy()
            existing = {item.id: item for item in self._read()}
            if api_key is None or api_key == "":
                if stored.key_blob is None:
                    stored.key_blob = existing.get(stored.id, stored).key_blob
            elif _dpapi_available():
                blob = dpapi_protect(api_key.encode("utf-8"))
                stored.key_blob = base64.b64encode(blob).decode("ascii")
                stored.state = "new" if stored.state == _NEEDS_KEY else stored.state
            else:
                stored.key_blob = None
                stored.state = _NEEDS_KEY
                stored.last_error = ("The API key was not stored: DPAPI is only available "
                                     "on Windows. Enter it again in this session.")
            rows = [item for item in self._read() if item.id != stored.id]
            rows.append(stored)
            self._write(rows)
            return stored.model_copy()

    def delete(self, identifier: str) -> bool:
        with self._lock:
            rows = self._read()
            remaining = [item for item in rows if item.id != identifier]
            if len(remaining) == len(rows):
                return False
            self._write(remaining)
            return True

    def replace_state(self, entry: ProviderEntry) -> None:
        """Persist a routing outcome without reverting concurrent edits.

        Only ``state``, ``last_error`` and ``checked_at`` come from the
        captured entry; label, URL, model, key and priority always come from
        the current stored record.
        """
        with self._lock:
            rows = self._read()
            written = False
            for index, item in enumerate(rows):
                if item.id == entry.id:
                    rows[index] = item.model_copy(update={
                        "state": entry.state, "last_error": entry.last_error[:400],
                        "checked_at": entry.checked_at})
                    written = True
                    break
            if written:
                self._write(rows)

    def resolve(self, entry: ProviderEntry) -> Provider:
        """Return the request ``Provider`` for ``entry`` (key decrypted)."""
        if entry.key_blob is None:
            if entry.state == _NEEDS_KEY:
                raise ProviderError("Enter the API key for this provider. Keys are only "
                                    "stored on disk with Windows DPAPI.")
            return Provider(base_url=entry.base_url, api_key="")
        try:
            blob = base64.b64decode(entry.key_blob, validate=True)
            key = dpapi_unprotect(blob).decode("utf-8")
        except (ValueError, OSError):
            raise ProviderError("Stored key is unreadable; enter it again.") from None
        return Provider(base_url=entry.base_url, api_key=key)
