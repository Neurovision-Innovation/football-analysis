"""Accepted media containers and their browser-facing MIME types."""
from pathlib import Path

MEDIA = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".m4v": "video/mp4",
}


def safe_name(filename: str) -> str:
    return Path((filename or "Recording").replace("\\", "/")).name


def media_extension(filename: str) -> str:
    extension = Path(safe_name(filename)).suffix.lower()
    if extension not in MEDIA:
        raise ValueError("Choose an MP4, MOV, M4V, WebM, or MKV recording.")
    return extension
