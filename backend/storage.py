"""Small filesystem helpers shared by jobs, uploads and the web server."""
import json
import os
import uuid
from pathlib import Path


def atomic_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A unique temporary name per write: a fixed name made interleaved
    # writers stomp each other's staging file mid-replace.
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    try:
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def directory_size(path: Path) -> int:
    total = 0
    if not Path(path).exists():
        return 0
    for entry in Path(path).rglob("*"):
        if entry.is_file():
            try:
                total += entry.stat().st_size
            except OSError:
                continue
    return total


def within_budget(path: Path, limit: int) -> bool:
    return directory_size(path) < max(0, int(limit))
