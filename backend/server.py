"""Local single-user web server.

The app is built by `create_app`, which owns one settings object, one job
repository, one upload store and one cancellable worker. Tests instantiate the
same factory with a temporary workspace.
"""
from contextlib import asynccontextmanager
from pathlib import Path
import base64
import hashlib
import hmac
import json
import math
import os
import re
import shutil
import subprocess
import time
from threading import Lock
from uuid import uuid4

import cv2
import numpy as np

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import hls, veo
from .analysis import analyze, analyze_pipe, detector_label
from .cache import SegmentCache
from .calibration import suggest_corners
from .config import Settings
from .jobs import FileJobRepository, JobService, JobState, TERMINAL, UnreadableJobRecord
from .llm import (Provider, ProviderError, ReportRequest, classify_provider_error,
                  list_models, write_report)
from .llm_registry import ProviderEntry, ProviderRegistry
from .media import media_extension, safe_name
from .security import AuditLog, BodyLimitMiddleware
from .sources import sampled_fingerprint
from .storage import directory_size
from .uploads import UploadError, UploadStore
from .worker import AnalysisWorker

DEFAULT_TEAMS = [{"id": "a", "name": "Team A", "color": "#101923"},
                 {"id": "b", "name": "Team B", "color": "#f9d45f"}]


class UploadBegin(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    size: int = Field(gt=0)


class UploadComplete(BaseModel):
    options: dict = Field(default_factory=dict)


class VeoJob(BaseModel):
    url: str = Field(min_length=1, max_length=2048)
    options: dict = Field(default_factory=dict)


class LocalJob(BaseModel):
    path: str = Field(min_length=1, max_length=1024)
    options: dict = Field(default_factory=dict)


class HLSJob(BaseModel):
    url: str = Field(min_length=1, max_length=2048)
    options: dict = Field(default_factory=dict)


class CalibrationRequest(BaseModel):
    image: str = Field(min_length=1, max_length=8 * 1024 * 1024)
    pitch: list[float] = Field(default_factory=lambda: [105, 68])


def validate_options(value) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Options must be a JSON object.")
    if "teams" in value:
        teams = value["teams"]
        if len(teams) != 2 or any(
            team.get("id") != expected or not isinstance(team.get("name"), str)
            or len(team["name"]) > 80 or not re.fullmatch(r"#[a-fA-F0-9]{6}", team.get("color", ""))
            for team, expected in zip(teams, ("a", "b"))
        ):
            raise ValueError("Provide two valid teams.")
    sample = value.get("sampleHz", 6)
    if not isinstance(sample, (int, float)) or not math.isfinite(float(sample)):
        raise ValueError("Invalid sample rate.")
    return value


def parse_options(raw: str | dict | None) -> dict:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return validate_options(raw)
    try:
        return validate_options(json.loads(raw))
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Options must be a JSON object.") from exc


def create_app(settings: Settings | None = None, analyzer=analyze) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    repository = FileJobRepository(settings.data_dir / "jobs")
    service = JobService(repository, settings)
    uploads = UploadStore(settings)
    audit = AuditLog(settings.data_dir / "audit.jsonl")
    worker = AnalysisWorker(service, analyzer)
    cache = SegmentCache(settings.data_dir / "cache")
    providers = ProviderRegistry(settings)
    submission = Lock()

    def prepare_veo(job, report, should_cancel):
        target = repository.path(job.id) / "source.mp4"
        result = veo.download(
            job.source["url"], target, limit=settings.upload_limit,
            report=lambda progress, message: report(progress * 0.15, message),
            should_cancel=should_cancel)
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return {
            "path": str(target),
            "size": result["size"],
            "sha256": digest,
            "fingerprint": sampled_fingerprint(target),
            "veo": {"id": result["id"], "title": result["title"],
                    "duration": result["duration"]},
        }

    def prepare_hls(job, report, should_cancel):
        """Prepare an HLS stream for pipe analysis.

        Returns the stream URL as the "path"; the worker will call
        ``analyze_pipe`` which spawns FFmpeg internally to decode the stream
        and pipe raw BGR24 frames to the analysis loop. No full MP4 is
        downloaded to disk; FFmpeg reads HLS segments directly from the CDN.
        """
        url = job.source["url"]
        width = int(job.options.get("width", 1280))
        height = int(job.options.get("height", 720))
        fps = float(job.options.get("fps", 25.0))
        start_ms = float(job.options.get("start") or 0) * 1000
        end_ms = float(job.options.get("end") or 0) * 1000

        options = dict(job.options)
        options["width"] = width
        options["height"] = height
        options["fps"] = fps
        if start_ms > 0:
            options["start"] = start_ms / 1000
        if end_ms > 0:
            options["end"] = end_ms / 1000

        # Hash the source URL for identity (no local file to hash)
        return {
            "path": url,
            "size": 0,
            "sha256": hashlib.sha256(url.encode("utf-8")).hexdigest(),
            "fingerprint": None,
            "hls": {"url": url, "width": width, "height": height, "fps": fps},
        }

    def submit_existing(job):
        path = job.source.get("path")
        if path and Path(path).is_file():
            worker.submit(job.id, Path(path))
        elif job.source.get("kind") == "veo":
            worker.submit(job.id, None, prepare=prepare_veo)
        elif job.source.get("kind") == "hls":
            worker.submit(job.id, None, prepare=prepare_hls)
        else:
            service.fail(job.id, "The source file is missing after a server restart.",
                         attempt=job.attempts)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.recover()
        uploads.recover()
        uploads.cleanup(settings.retention_hours * 3600)
        for job in service.queued():
            submit_existing(job)
        yield
        worker.shutdown(wait=False)

    app = FastAPI(title="Neurovision Football Studio", lifespan=lifespan)
    app.state.settings = settings
    app.state.repository = repository
    app.state.service = service
    app.state.uploads = uploads
    app.state.worker = worker
    app.state.audit = audit
    app.add_middleware(BodyLimitMiddleware, api_limit=settings.api_limit,
                       upload_limit=settings.upload_limit)
    # Timelines for long matches reach hundreds of megabytes uncompressed;
    # gzip typically shrinks them 4-5x for browser playback.
    app.add_middleware(GZipMiddleware, minimum_size=2048)

    def budget(expected: int = 0) -> None:
        if directory_size(settings.data_dir) + expected > settings.storage_bytes:
            raise HTTPException(507, "The storage budget is exhausted. Remove old jobs or raise it.")

    def job_or_404(identifier: str):
        try:
            return service.get(identifier)
        except KeyError as exc:
            raise HTTPException(404) from exc
        except UnreadableJobRecord as exc:
            # The record exists but could not be decoded. This is not "missing":
            # returning 404 here made transient Windows share errors look like a
            # deleted job to the browser.
            raise HTTPException(
                503, "The job record is temporarily unreadable. Retry shortly.") from exc
        except ValueError as exc:
            raise HTTPException(404) from exc

    def source_path(job) -> Path:
        raw = job.source.get("path")
        if not raw:
            raise HTTPException(409, "The job has no stored source file.")
        path = Path(raw)
        if not path.is_file():
            raise HTTPException(409, "The source file is missing. Upload it again.")
        return path

    @app.middleware("http")
    async def require_basic_auth(request: Request, call_next):
        if not settings.auth_user or request.url.path == "/api/health":
            return await call_next(request)
        header = request.headers.get("authorization", "")
        scheme, _, encoded = header.partition(" ")
        if scheme.lower() == "basic" and encoded:
            try:
                decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
            except (ValueError, UnicodeDecodeError):
                decoded = ""
            user, separator, password = decoded.partition(":")
            if (separator and hmac.compare_digest(user, settings.auth_user)
                    and hmac.compare_digest(password, settings.auth_password)):
                return await call_next(request)
        return JSONResponse(
            {"detail": "Authentication required."}, status_code=401,
            headers={"WWW-Authenticate": 'Basic realm="Neurovision Football Studio", charset="UTF-8"'})

    @app.middleware("http")
    async def restrict_browser_writes(request: Request, call_next):
        origin = request.headers.get("origin")
        if (request.method in {"POST", "PUT", "DELETE"} and request.url.path.startswith("/api/")
                and origin and origin != f"{request.url.scheme}://{request.headers.get('host')}"):
            return JSONResponse({"detail": "Use the Football Studio page on the same origin."},
                                status_code=403)
        return await call_next(request)

    class ModelsRequest(BaseModel):
        base_url: str = ""
        api_key: str = Field(default="", max_length=4096)
        provider_id: str = Field(default="", max_length=64)

    @app.post("/api/llm/models")
    def llm_models(request: ModelsRequest):
        if request.provider_id:
            entries = [entry for entry in providers.load() if entry.id == request.provider_id]
            if not entries:
                raise HTTPException(404, "The named provider is not configured.")
            try:
                provider = providers.resolve(entries[0])
            except ProviderError as exc:
                raise HTTPException(502, str(exc)) from exc
        elif len(request.base_url) >= 8:
            provider = Provider(base_url=request.base_url[:400], api_key=request.api_key)
        else:
            raise HTTPException(422, "Send the provider base URL or a configured provider_id.")
        try:
            return {"models": list_models(provider)}
        except ProviderError as exc:
            audit.record("llm.models", base_url=provider.base_url, ok=False, error=str(exc))
            raise HTTPException(502, str(exc)) from exc

    class ProviderUpsert(BaseModel):
        label: str = Field(min_length=1, max_length=80)
        base_url: str = Field(min_length=8, max_length=400)
        model: str = Field(default="", max_length=240)
        enabled: bool = True
        priority: int = Field(default=100, ge=1, le=1000)
        api_key: str = Field(default="", max_length=4096)

    QUOTA_COOLDOWN_S = 1800

    def public_provider(entry: ProviderEntry) -> dict:
        data = entry.model_dump()
        data.pop("key_blob", None)
        return data

    def ordered_candidates(entries: list[ProviderEntry]) -> list[ProviderEntry]:
        now = time.time()
        return [entry for entry in sorted(
            (item for item in entries if item.enabled),
            key=lambda item: (item.priority, item.id))
            if not (entry.state == "quota_exhausted"
                    and now - entry.checked_at < QUOTA_COOLDOWN_S)]

    @app.get("/api/llm/providers")
    def llm_providers():
        return {"providers": [public_provider(entry) for entry in providers.load()]}

    @app.put("/api/llm/providers/{identifier}")
    def llm_provider_put(identifier: str, payload: ProviderUpsert):
        entry = ProviderEntry(id=identifier, label=payload.label, base_url=payload.base_url,
                              model=payload.model, enabled=payload.enabled,
                              priority=payload.priority)
        stored = providers.upsert(entry, api_key=payload.api_key or None)
        audit.record("llm.provider.put", id=identifier, base_url=payload.base_url)
        return public_provider(stored)

    @app.delete("/api/llm/providers/{identifier}")
    def llm_provider_delete(identifier: str):
        if not providers.delete(identifier):
            raise HTTPException(404)
        audit.record("llm.provider.delete", id=identifier)
        return {"deleted": identifier}

    def mark_provider(entry: ProviderEntry, state: str, error: str = "") -> None:
        providers.replace_state(entry.model_copy(
            update={"state": state, "last_error": error[:400],
                    "checked_at": time.time()}))

    def run_report(options: ReportRequest) -> tuple[dict, ProviderEntry | None]:
        """Write the report, honouring the provider chain when requested."""
        if options.provider_id:
            entries = [entry for entry in providers.load() if entry.id == options.provider_id]
            if not entries:
                raise HTTPException(404, "The named provider is not configured.")
            options = options.model_copy(deep=True)
            if entries[0].model:
                options.model = entries[0].model
            options.provider = providers.resolve(entries[0])
            try:
                return write_report(options), entries[0]
            finally:
                pass
        last_error: ProviderError | None = None
        for entry in ordered_candidates(providers.load()):
            try:
                resolved = providers.resolve(entry)
                attempt = options.model_copy(deep=True)
                attempt.provider = resolved
                if entry.model:
                    attempt.model = entry.model
                audit.record("llm.report", provider_id=entry.id, base_url=entry.base_url,
                             model=attempt.model)
                report = write_report(attempt)
            except ProviderError as exc:
                last_error = exc
                kind = classify_provider_error(exc)
                mark_provider(entry, "quota_exhausted" if kind == "quota" else
                              ("auth_error" if kind == "auth" else "error"), str(exc))
                audit.record("llm.report", provider_id=entry.id, ok=False,
                             state=kind, error=str(exc))
                continue
            mark_provider(entry, "ok")
            return report, entry
        # Legacy direct-provider request: the chain is empty (nothing
        # configured or everything cooling down) or every candidate failed —
        # honour what the request itself supplied, without touching stored
        # state. A raise here is the 502 the caller maps.
        return write_report(options), None

    @app.post("/api/llm/report")
    def llm_report(options: ReportRequest):
        # Record the caller-supplied credentials through the redacting audit
        # log exactly as before the provider chain existed: this is the
        # regression guard that browser keys never reach disk in plaintext.
        audit.record("llm.report", base_url=options.provider.base_url, model=options.model,
                     api_key=options.provider.api_key.get_secret_value())
        try:
            report, served_by = run_report(options)
        except ProviderError as exc:
            audit.record("llm.report", ok=False, error=str(exc))
            raise HTTPException(502, str(exc)) from exc
        if served_by is not None:
            report["served_by"] = {"id": served_by.id, "label": served_by.label}
        return report

    @app.post("/api/calibration/suggest")
    def calibration_suggest(payload: CalibrationRequest):
        if len(payload.pitch) != 2 or not all(math.isfinite(n) and n > 0 for n in payload.pitch):
            raise HTTPException(422, "Pitch dimensions must be positive.")
        header, _, encoded = payload.image.partition(",")
        if not header.startswith("data:image/") or not encoded:
            raise HTTPException(422, "Send the current frame as a base64 image data URL.")
        try:
            raw = base64.b64decode(encoded, validate=True)
            frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (ValueError, TypeError, cv2.error) as exc:
            raise HTTPException(422, "The frame could not be decoded.") from exc
        if frame is None or frame.size == 0:
            raise HTTPException(422, "The frame could not be decoded.")
        result = suggest_corners(frame, payload.pitch)
        audit.record("calibration.suggest", method=result["method"],
                     confidence=result["confidence"])
        return result

    @app.get("/api/health")
    def health():
        return {
            "ok": True,
            "detector": detector_label(),
            "hls": hls.available(),
            "llm_provider": settings.llm_provider or "http-proxy",
            "airllm_model": settings.airllm_model or None,
            "storage": {"used": directory_size(settings.data_dir),
                        "limit": settings.storage_bytes},
            "limits": {"upload": settings.upload_limit, "api": settings.api_limit,
                       "chunk": settings.chunk_limit, "max_pending": settings.max_pending},
            "jobs": {"pending": service.pending()},
        }

    @app.get("/api/jobs")
    def jobs():
        return {"jobs": [job.status() for job in service.all_jobs()]}

    @app.post("/api/jobs/veo", status_code=202)
    def submit_veo(payload: VeoJob):
        try:
            identifier = veo.match_id(payload.url)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            config = validate_options(payload.options)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        with submission:
            if service.pending() >= settings.max_pending:
                raise HTTPException(429, "Wait for a running analysis to finish.")
            config["title"] = str(config.get("title") or f"Veo {identifier}")[:140]
            job = service.create({
                "kind": "veo",
                "url": f"https://app.veo.co/matches/{identifier}/",
                "path": "",
            }, config)
            worker.submit(job.id, None, prepare=prepare_veo)
            audit.record("job.submit", job=job.id, source="veo", match=identifier)
            return {"id": job.id}

    @app.post("/api/jobs/hls", status_code=202)
    def submit_hls(payload: HLSJob):
        try:
            config = validate_options(payload.options)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        with submission:
            if service.pending() >= settings.max_pending:
                raise HTTPException(429, "Wait for a running analysis to finish.")
            config["title"] = str(config.get("title") or "HLS stream")[:140]
            job = service.create({
                "kind": "hls",
                "url": payload.url,
                "path": "",
            }, config)
            worker.submit(job.id, None, prepare=prepare_hls)
            audit.record("job.submit", job=job.id, source="hls", url=payload.url)
            return {"id": job.id}

    @app.post("/api/jobs", status_code=202)
    def submit(file: UploadFile = File(...), options: str = Form("{}")):
        try:
            config = parse_options(options)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        filename = safe_name(file.filename)
        try:
            extension = media_extension(filename)
        except ValueError as exc:
            raise HTTPException(415, str(exc)) from exc
        if file.size is not None:
            budget(file.size)
        with submission:
            if service.pending() >= settings.max_pending:
                raise HTTPException(429, "Wait for a running analysis to finish.")
            config["title"] = str(config.get("title") or Path(filename).stem)[:140]
            job = service.create({"filename": filename, "extension": extension,
                                  "size": file.size, "path": ""}, config)
            target = repository.path(job.id) / ("source" + extension)
            try:
                size = 0
                with target.open("xb") as destination:
                    while chunk := file.file.read(1024 * 1024):
                        size += len(chunk)
                        if size > settings.upload_limit:
                            raise HTTPException(413, "Recording exceeds the configured upload limit.")
                        destination.write(chunk)
                budget(0)
                import hashlib
                digest = hashlib.sha256()
                with target.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        digest.update(chunk)
                job.source.update({"size": size, "sha256": digest.hexdigest(),
                                   "fingerprint": sampled_fingerprint(target),
                                   "path": str(target)})
                repository.save(job)
                worker.submit(job.id, target)
                audit.record("job.submit", job=job.id, bytes=size)
                return {"id": job.id}
            except Exception:
                repository.delete(job.id)
                raise

    @app.get("/api/jobs/{identifier}/source")
    def source(identifier: str):
        job = job_or_404(identifier)
        return FileResponse(source_path(job))

    @app.get("/api/jobs/{identifier}/hls/{asset}")
    def hls_asset(identifier: str, asset: str):
        job = job_or_404(identifier)
        source_file = source_path(job)
        target = repository.path(job.id) / "hls"
        if asset == "index.m3u8":
            try:
                playlist = hls.ensure_playlist(source_file, target,
                                                segment_seconds=hls.segment_seconds())
            except hls.HlsError as exc:
                raise HTTPException(503, str(exc)) from exc
            return FileResponse(playlist, media_type="application/vnd.apple.mpegurl")
        if not re.fullmatch(r"segment-\d{5}\.ts", asset):
            raise HTTPException(404, "HLS segment not found.")
        segment = target / asset
        if not segment.is_file():
            raise HTTPException(404, "HLS segment not found.")
        return FileResponse(segment, media_type="video/mp2t")

    @app.get("/api/jobs/{identifier}")
    def status(identifier: str):
        return job_or_404(identifier).status()

    @app.get("/api/jobs/{identifier}/timeline")
    def timeline(identifier: str):
        job = job_or_404(identifier)
        if job.state is not JobState.DONE:
            raise HTTPException(409, "The timeline is not ready.")
        path = repository.path(identifier) / "timeline.json"
        if not path.is_file():
            raise HTTPException(404, "The timeline file is missing. The job may have been interrupted—try retrying.")
        return FileResponse(path, media_type="application/json")

    @app.get("/api/jobs/{identifier}/players")
    def players(identifier: str):
        """Per-actor report extracted from the finished timeline."""
        job = job_or_404(identifier)
        if job.state is not JobState.DONE:
            raise HTTPException(409, "The timeline is not ready.")
        path = repository.path(identifier) / "timeline.json"
        if not path.is_file():
            raise HTTPException(404, "The timeline file is missing.")
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(503, "The timeline record is unreadable.") from exc
        return {"actors": document.get("actors", {}),
                "players": document.get("players", {}),
                "landmarks": document.get("landmarks", [])}

    @app.post("/api/jobs/{identifier}/cancel", status_code=202)
    def cancel(identifier: str):
        job = worker.cancel(identifier)
        if job is None:
            raise HTTPException(404)
        audit.record("job.cancel", job=identifier)
        return job.status()

    @app.post("/api/jobs/{identifier}/retry", status_code=202)
    def retry(identifier: str):
        try:
            job = service.retry(identifier)
        except KeyError as exc:
            raise HTTPException(404) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if job.source.get("kind") != "veo":
            try:
                source_path(job)
            except HTTPException:
                service.fail(job.id, "The stored source file is missing. Upload it again.",
                             attempt=job.attempts)
                raise
        submit_existing(job)
        audit.record("job.retry", job=identifier, attempt=job.attempts)
        return job.status()

    @app.delete("/api/jobs/{identifier}")
    def delete(identifier: str):
        job = job_or_404(identifier)
        if job.state not in TERMINAL:
            raise HTTPException(409, "Cancel a running job before deleting it.")
        repository.delete(identifier)
        audit.record("job.delete", job=identifier)
        return {"deleted": identifier}

    @app.post("/api/jobs/local", status_code=202)
    def submit_local(payload: LocalJob):
        try:
            config = validate_options(payload.options)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        requested = Path(payload.path)
        if not requested.is_absolute():
            requested = settings.data_dir / requested
        try:
            resolved = requested.resolve()
            resolved.relative_to(settings.data_dir.resolve())
        except (ValueError, OSError) as exc:
            raise HTTPException(403, "Only footage inside the configured data directory can be imported.") from exc
        if not resolved.is_file():
            raise HTTPException(404, "The local source file was not found.")
        try:
            extension = media_extension(safe_name(resolved.name))
        except ValueError as exc:
            raise HTTPException(415, str(exc)) from exc
        with submission:
            if service.pending() >= settings.max_pending:
                raise HTTPException(429, "Wait for a running analysis to finish.")
            config["title"] = str(config.get("title") or resolved.stem)[:140]
            job = service.create({
                "kind": "local",
                "path": str(resolved),
                "filename": resolved.name,
                "extension": extension,
                "size": resolved.stat().st_size,
            }, config)
            worker.submit(job.id, resolved)
            audit.record("job.submit", job=job.id, source="local", bytes=resolved.stat().st_size)
            return {"id": job.id}

    @app.post("/api/uploads", status_code=202)
    def begin_upload(body: UploadBegin):
        budget(body.size)
        try:
            upload = uploads.begin(body.filename, body.size)
        except ValueError as exc:
            raise HTTPException(415, str(exc)) from exc
        except UploadError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        audit.record("upload.begin", upload=upload.id, bytes=upload.expected_size)
        return {"id": upload.id, "received": upload.received}

    @app.put("/api/uploads/{identifier}")
    async def append_upload(identifier: str, request: Request):
        try:
            upload = uploads.status(identifier)
        except UploadError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                             request.headers.get("content-range", ""))
        if not match:
            raise HTTPException(400, "A Content-Range header is required.")
        start, end, total = (int(part) for part in match.groups())
        if total != upload.expected_size or end < start:
            raise HTTPException(409, {"message": "The range does not match this upload.",
                                      "expected": upload.received})
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                if int(declared) > settings.chunk_limit:
                    raise HTTPException(413, "Upload chunk exceeds the configured chunk limit.")
            except ValueError as exc:
                raise HTTPException(400, "Invalid Content-Length header.") from exc
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > settings.chunk_limit:
                raise HTTPException(413, "Upload chunk exceeds the configured chunk limit.")
        if len(body) != end - start + 1:
            raise HTTPException(409, {"message": "The chunk length does not match Content-Range.",
                                      "expected": upload.received})
        try:
            upload = uploads.append(identifier, start, bytes(body))
        except UploadError as exc:
            detail = {"message": str(exc), "expected": getattr(exc, "expected", upload.received)}
            raise HTTPException(exc.status_code, detail) from exc
        return {"id": upload.id, "received": upload.received, "size": upload.expected_size}

    @app.post("/api/uploads/{identifier}/complete", status_code=202)
    def complete_upload(identifier: str, body: UploadComplete):
        try:
            config = parse_options(body.options)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            upload, path = uploads.complete(identifier, config)
        except UploadError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        with submission:
            if service.pending() >= settings.max_pending:
                raise HTTPException(429, "Wait for a running analysis to finish.")
            budget(0)
            config["title"] = str(config.get("title") or Path(upload.filename).stem)[:140]
            job = service.create({
                "filename": upload.filename,
                "extension": upload.extension,
                "size": upload.expected_size,
                "sha256": upload.sha256,
                "path": "",
            }, config)
            target = repository.path(job.id) / ("source" + upload.extension)
            try:
                shutil.move(str(path), str(target))
                job.source["path"] = str(target)
                job.source["fingerprint"] = sampled_fingerprint(target)
                repository.save(job)
                uploads.discard(identifier)
                worker.submit(job.id, target)
            except Exception:
                repository.delete(job.id)
                raise
        audit.record("upload.complete", upload=identifier, job=job.id,
                     sha256=upload.sha256, bytes=upload.expected_size)
        return job.status()

    @app.delete("/api/uploads/{identifier}")
    def abort_upload(identifier: str):
        try:
            uploads.discard(identifier)
        except UploadError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        return {"deleted": identifier}

    @app.post("/api/maintenance/cleanup")
    def maintenance_cleanup():
        removed = service.cleanup()
        expired_uploads = uploads.cleanup(settings.retention_hours * 3600)
        uploads.recover()
        audit.record("maintenance.cleanup", removed=removed, uploads=expired_uploads)
        return {"removed": removed, "uploads": expired_uploads}

    @app.exception_handler(UploadError)
    async def upload_error(_request, exc: UploadError):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)

    dist = settings.root / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="studio")
    return app


app = create_app()
