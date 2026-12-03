"""Local single-user web server.

The app is built by `create_app`, which owns one settings object, one job
repository, one upload store and one cancellable worker. Tests instantiate the
same factory with a temporary workspace.
"""
from contextlib import asynccontextmanager
from pathlib import Path
import json
import math
import os
import re
import shutil
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .analysis import analyze
from .config import Settings
from .jobs import FileJobRepository, JobService, JobState, TERMINAL
from .llm import Provider, ProviderError, ReportRequest, list_models, write_report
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
    submission = Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.recover()
        uploads.recover()
        uploads.cleanup(settings.retention_hours * 3600)
        for job in service.queued():
            path = job.source.get("path")
            if path and Path(path).is_file():
                worker.submit(job.id, Path(path))
            else:
                service.fail(job.id, "The source file is missing after a server restart.")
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

    def budget(expected: int = 0) -> None:
        if directory_size(settings.data_dir) + expected > settings.storage_bytes:
            raise HTTPException(507, "The storage budget is exhausted. Remove old jobs or raise it.")

    def job_or_404(identifier: str):
        try:
            return service.get(identifier)
        except (KeyError, ValueError) as exc:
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
    async def restrict_browser_writes(request: Request, call_next):
        origin = request.headers.get("origin")
        if (request.method in {"POST", "PUT", "DELETE"} and request.url.path.startswith("/api/")
                and origin and origin != f"{request.url.scheme}://{request.headers.get('host')}"):
            return JSONResponse({"detail": "Use the Football Studio page on the same origin."},
                                status_code=403)
        return await call_next(request)

    @app.post("/api/llm/models")
    def llm_models(provider: Provider):
        try:
            return {"models": list_models(provider)}
        except ProviderError as exc:
            audit.record("llm.models", base_url=provider.base_url, ok=False, error=str(exc))
            raise HTTPException(502, str(exc)) from exc

    @app.post("/api/llm/report")
    def llm_report(options: ReportRequest):
        audit.record("llm.report", base_url=options.provider.base_url, model=options.model,
                     api_key=options.provider.api_key.get_secret_value())
        try:
            return write_report(options)
        except ProviderError as exc:
            audit.record("llm.report", base_url=options.provider.base_url, model=options.model,
                         ok=False, error=str(exc))
            raise HTTPException(502, str(exc)) from exc

    @app.get("/api/health")
    def health():
        return {
            "ok": True,
            "detector": "YOLO" if os.environ.get("FOOTBALL_YOLO_MODEL") else "HOG",
            "storage": {"used": directory_size(settings.data_dir),
                        "limit": settings.storage_bytes},
            "limits": {"upload": settings.upload_limit, "api": settings.api_limit,
                       "chunk": settings.chunk_limit, "max_pending": settings.max_pending},
            "jobs": {"pending": service.pending()},
        }

    @app.get("/api/jobs")
    def jobs():
        return {"jobs": [job.status() for job in repository.list()]}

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
            raise HTTPException(404)
        return FileResponse(path, media_type="application/json")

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
        try:
            path = source_path(job)
        except HTTPException:
            service.fail(job.id, "The stored source file is missing. Upload it again.",
                         attempt=job.attempts)
            raise
        worker.submit(job.id, path)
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
