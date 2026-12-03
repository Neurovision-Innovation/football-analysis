"""Sampled source identity shared with the browser.

A full SHA-256 remains the authoritative digest for uploaded media. The
sampled fingerprint lets the browser detect a wrong local attachment without
reading a multi-gigabyte file. It is explicitly labelled as sampled.
"""
from pathlib import Path
import hashlib

SAMPLE_BYTES = 1024 * 1024
ALGORITHM = "sha256-sampled-v1"


def sample_plan(size: int) -> tuple[list[int], int]:
    size = int(size)
    if size <= 0:
        return [], 0
    if size <= 3 * SAMPLE_BYTES:
        return [0], size
    sample = SAMPLE_BYTES
    return [0, (size - sample) // 2, size - sample], sample


def fingerprint_header(size: int, offsets: list[int], sample_bytes: int) -> bytes:
    return (f"{ALGORITHM}\n{size}\n{','.join(str(offset) for offset in offsets)}\n"
            f"{sample_bytes}\n").encode("utf-8")


def sampled_fingerprint(path: Path) -> dict:
    path = Path(path)
    size = path.stat().st_size
    offsets, sample_bytes = sample_plan(size)
    digest = hashlib.sha256()
    digest.update(fingerprint_header(size, offsets, sample_bytes))
    with path.open("rb") as stream:
        for offset in offsets:
            stream.seek(offset)
            digest.update(stream.read(sample_bytes))
    return {
        "algorithm": ALGORITHM,
        "digest": digest.hexdigest(),
        "size": size,
        "sample_bytes": sample_bytes,
        "offsets": offsets,
    }
