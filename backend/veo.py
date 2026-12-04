"""Resolve and download an authorized Veo match recording.

Veo match pages expose a small JSON API. The API returns signed CDN URLs for
the follow-cam rendering. Only the app.veo.co match URL is accepted, and only
video URLs returned for that match on Veo's CDN are downloaded. The signed
URL is used immediately; it is not stored in the job record.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .errors import AnalysisCancelled

API_BASE = "https://app.veo.co/api/app/matches"
MATCH_PATH = re.compile(r"^/matches/([A-Za-z0-9_-]+)/?$")
VEO_HOST = "app.veo.co"
CDN_HOST = "veocdn.com"
BROWSER_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/131.0.0.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://app.veo.co",
}


class VeoError(RuntimeError):
    """A Veo link could not be resolved or downloaded."""


def match_id(value: str) -> str:
    """Return the match id from an app.veo.co match URL."""
    raw = str(value or "").strip()
    parsed = urlsplit(raw)
    if (parsed.scheme != "https" or (parsed.hostname or "").lower() != VEO_HOST
            or parsed.username or parsed.password):
        raise ValueError("Enter a Veo match URL from https://app.veo.co/matches/.")
    found = MATCH_PATH.fullmatch(parsed.path)
    if not found:
        raise ValueError("Enter a Veo match URL from https://app.veo.co/matches/.")
    return found.group(1)


def _request(url: str, referer: str) -> Request:
    headers = dict(BROWSER_HEADERS)
    headers["Referer"] = referer
    return Request(url, headers=headers)


def _open(request: Request):
    return urlopen(request, timeout=60)


def _json(url: str, referer: str):
    try:
        with _open(_request(url, referer)) as response:
            payload = response.read()
    except HTTPError as exc:
        if exc.code in {401, 403}:
            raise VeoError(
                "Veo refused this match. Open it while signed in to the same "
                "Veo account, or attach an authorized Follow Cam export."
            ) from exc
        if exc.code == 404:
            raise VeoError("This Veo match was not found or is no longer available.") from exc
        raise VeoError(f"Veo returned HTTP {exc.code}.") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise VeoError("Could not reach Veo to resolve this match.") from exc
    try:
        return json.loads(payload.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise VeoError("Veo returned an unreadable match response.") from exc


def _is_cdn_url(value: str) -> bool:
    parsed = urlsplit(value)
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and (host == CDN_HOST or host.endswith("." + CDN_HOST))


def _choose_video(videos) -> dict:
    if not isinstance(videos, list):
        raise VeoError("Veo returned an unexpected video list.")
    candidates = []
    for item in videos:
        if not isinstance(item, dict):
            continue
        if item.get("availability") not in {None, "available"}:
            continue
        if item.get("mime_type") not in {None, "video/mp4"}:
            continue
        if item.get("render_type") == "panorama":
            continue
        url = item.get("url")
        if not isinstance(url, str) or not _is_cdn_url(url):
            continue
        candidates.append({
            "url": url,
            "height": int(item.get("height") or 0),
            "width": int(item.get("width") or 0),
            "mime_type": item.get("mime_type") or "video/mp4",
            "render_type": item.get("render_type"),
        })
    if not candidates:
        raise VeoError(
            "No downloadable follow-cam video is available for this Veo match. "
            "Open the match in Veo or attach the authorized export."
        )
    return max(candidates, key=lambda item: (
        1 if item["render_type"] == "standard" else 0,
        item["height"], item["width"],
    ))


def resolve(value: str) -> dict:
    """Resolve a match URL to its metadata and best follow-cam MP4 URL."""
    identifier = match_id(value)
    referer = f"https://{VEO_HOST}/matches/{identifier}/"
    metadata = _json(f"{API_BASE}/{identifier}", referer)
    videos = _json(f"{API_BASE}/{identifier}/videos", referer)
    if not isinstance(metadata, dict):
        raise VeoError("Veo returned an unexpected match response.")
    return {
        "id": identifier,
        "title": str(metadata.get("title") or f"Veo match {identifier}")[:140],
        "duration": float(metadata.get("duration") or 0),
        "video": _choose_video(videos),
    }


def download(value: str, target: Path | str, *, limit: int,
             report: Callable[[float, str], None] = lambda *_: None,
             should_cancel: Callable[[], bool] | None = None) -> dict:
    """Stream the best follow-cam MP4 to ``target``.

    The caller owns the job state. This function removes a partial file on any
    failure, checks cancellation between chunks, and never exceeds ``limit``.
    """
    if limit <= 0:
        raise ValueError("The download limit must be positive.")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    info = resolve(value)
    video = info["video"]
    report(0.0, f"Resolving Veo match {info['title']}")
    temporary = target.with_name(target.name + ".part")
    size = 0
    try:
        try:
            response = _open(Request(video["url"], headers={
                "User-Agent": BROWSER_HEADERS["User-Agent"],
                "Referer": f"https://{VEO_HOST}/matches/{info['id']}/",
            }))
            with response:
                content_type = (response.headers.get("Content-Type") or "").lower()
                if "text/html" in content_type:
                    raise VeoError("Veo returned a web page instead of a video. "
                                   "Open the match in Veo or attach the authorized export.")
                total = int(response.headers.get("Content-Length") or 0)
                if total > limit:
                    raise VeoError(
                        f"This Veo recording is {total} bytes, above the configured "
                        f"upload limit of {limit} bytes."
                    )
                with temporary.open("wb") as destination:
                    while True:
                        if should_cancel is not None and should_cancel():
                            raise AnalysisCancelled()
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > limit:
                            raise VeoError(
                                f"This Veo recording exceeds the configured upload "
                                f"limit of {limit} bytes."
                            )
                        destination.write(chunk)
                        if total:
                            report(min(1.0, size / total),
                                   f"Downloading Veo {size * 100 // total}%")
        except HTTPError as exc:
            if exc.code in {401, 403}:
                raise VeoError("Veo refused the recording download. Use an "
                               "authorized match link or attach the export.") from exc
            raise VeoError(f"Veo recording download returned HTTP {exc.code}.") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise VeoError("The Veo recording download was interrupted.") from exc
        if size == 0:
            raise VeoError("Veo returned an empty recording.")
        temporary.replace(target)
        report(1.0, f"Downloaded {info['title']}")
        return {**info, "size": size,
                "content_type": video.get("mime_type") or "video/mp4"}
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)
