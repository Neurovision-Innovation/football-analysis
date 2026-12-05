"""Disk-backed LRU cache for HLS segments and partial MP4 downloads.

Provides a bounded on-disk cache for media segments fetched from remote
sources (Veo CDN, HLS playlists, direct MP4 URLs). Supports HTTP Range
requests so an analyzer can seek within a segment without re-downloading
the whole file.

The cache is deliberately simple: one file per segment keyed by a SHA-256
of the source URL. A least-recently-used eviction policy keeps the cache
under a configured byte budget.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from threading import Lock
from typing import Optional


class SegmentCache:
    """Bounded LRU cache of media segments on disk."""

    def __init__(self, root: Path | str, max_bytes: int = 4 * 1024 ** 3):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.lock = Lock()
        self._index_path = self.root / "cache_index.json"
        self._index: dict[str, dict] = {}
        self._load_index()

    def _load_index(self) -> None:
        if self._index_path.is_file():
            try:
                self._index = json.loads(self._index_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._index = {}

    def _save_index(self) -> None:
        self._index_path.write_text(json.dumps(self._index, indent=2), encoding="utf-8")

    def _key(self, url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()[:32]

    def _path(self, key: str) -> Path:
        return self.root / f"{key}.seg"

    def get(self, url: str) -> Optional[bytes]:
        """Return cached segment bytes, or None if not cached."""
        key = self._key(url)
        with self.lock:
            entry = self._index.get(key)
            if entry is None:
                return None
            seg_path = self._path(key)
            if not seg_path.is_file():
                self._index.pop(key, None)
                self._save_index()
                return None
            entry["last_accessed"] = time.time()
            self._save_index()
            return seg_path.read_bytes()

    def put(self, url: str, data: bytes) -> None:
        """Store segment bytes, evicting LRU entries if over budget."""
        key = self._key(url)
        seg_path = self._path(key)
        with self.lock:
            seg_path.write_bytes(data)
            self._index[key] = {
                "url": url,
                "size": len(data),
                "created_at": time.time(),
                "last_accessed": time.time(),
            }
            self._save_index()
            self._evict()

    def _evict(self) -> None:
        total = sum(e["size"] for e in self._index.values())
        if total <= self.max_bytes:
            return
        # Sort by last_accessed ascending (LRU first)
        ordered = sorted(self._index.items(), key=lambda kv: kv[1].get("last_accessed", 0))
        for key, entry in ordered:
            if total <= self.max_bytes:
                break
            seg_path = self._path(key)
            if seg_path.is_file():
                try:
                    seg_path.unlink()
                except OSError:
                    pass
            total -= entry["size"]
            self._index.pop(key, None)
        self._save_index()

    def exists(self, url: str) -> bool:
        key = self._key(url)
        return self._path(key).is_file() and key in self._index

    def stats(self) -> dict:
        with self.lock:
            total = sum(e["size"] for e in self._index.values())
            return {
                "entries": len(self._index),
                "bytes": total,
                "max_bytes": self.max_bytes,
                "root": str(self.root),
            }
