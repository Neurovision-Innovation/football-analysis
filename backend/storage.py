"""Small filesystem helpers shared by jobs, uploads and the web server."""
import json
import os
from pathlib import Path


def atomic_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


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
