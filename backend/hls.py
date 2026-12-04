"""On-demand HLS segmentation without re-encoding the source video.

The player can request a VOD playlist and byte-range segments. ffmpeg copies the
source streams into MPEG-TS segments; the original recording is not modified and
no new full-length video is produced.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from threading import Lock
from uuid import uuid4


class HlsError(RuntimeError):
    """HLS segmentation could not be completed."""


_locks: dict[str, Lock] = {}
_locks_guard = Lock()


def ffmpeg_path() -> str | None:
    configured = os.environ.get("FOOTBALL_FFMPEG")
    if configured:
        return configured if Path(configured).is_file() else None
    return shutil.which("ffmpeg")


def available() -> bool:
    return ffmpeg_path() is not None


def segment_seconds() -> int:
    raw = os.environ.get("FOOTBALL_HLS_SECONDS", "6")
    try:
        value = int(str(raw).strip())
    except ValueError:
        return 6
    return max(2, min(30, value))


def _lock_for(target: Path) -> Lock:
    with _locks_guard:
        return _locks.setdefault(str(target.resolve()), Lock())


def ensure_playlist(source: Path | str, target: Path | str, *, segment_seconds: int = 6) -> Path:
    """Return a VOD playlist, generating it from ``source`` on first use."""
    source = Path(source)
    target = Path(target)
    playlist = target / "index.m3u8"
    if not source.is_file():
        raise HlsError("The source video is missing; HLS cannot be generated.")
    if playlist.is_file() and playlist.stat().st_mtime >= source.stat().st_mtime:
        return playlist
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise HlsError("FFmpeg is not installed; HLS playback is unavailable.")
    segment_seconds = max(2, min(30, int(segment_seconds)))
    with _lock_for(target):
        if playlist.is_file() and playlist.stat().st_mtime >= source.stat().st_mtime:
            return playlist
        temporary = target.with_name(f"{target.name}.tmp-{uuid4().hex}")
        try:
            temporary.mkdir(parents=True, exist_ok=False)
            command = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(source), "-c", "copy", "-f", "hls",
                "-hls_time", str(segment_seconds),
                "-hls_playlist_type", "vod",
                "-hls_flags", "independent_segments",
                "-hls_segment_filename", str(temporary / "segment-%05d.ts"),
                str(temporary / "index.m3u8"),
            ]
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=3600, check=False)
            generated = temporary / "index.m3u8"
            if completed.returncode != 0 or not generated.is_file():
                detail = (completed.stderr or completed.stdout or "unknown ffmpeg error").strip()
                raise HlsError(f"HLS segmentation failed: {detail[-700:]}")
            if not any(temporary.glob("segment-*.ts")):
                raise HlsError("HLS segmentation produced no media segments.")
            if target.exists():
                shutil.rmtree(target)
            temporary.rename(target)
            return target / "index.m3u8"
        except HlsError:
            raise
        except (OSError, subprocess.SubprocessError) as exc:
            raise HlsError(f"HLS segmentation failed: {exc}") from exc
        finally:
            if temporary.exists():
                shutil.rmtree(temporary, ignore_errors=True)
