"""Single-user local web server. Bind to loopback."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .analysis import analyze
from .llm import Provider, ProviderError, ReportRequest, list_models, write_report

ROOT = Path(__file__).resolve().parents[1]
JOBS = Path(os.environ.get("FOOTBALL_DATA", ROOT / "data")).resolve()
LIMIT = int(os.environ.get("FOOTBALL_UPLOAD_BYTES", 20 * 1024**3))
MAX_PENDING = 3
WORKER = ThreadPoolExecutor(max_workers=1)
PERMIT = Lock()
pending = 0
app = FastAPI(title="Neurovision Football Studio")
JOB_ID = re.compile(r"[a-f0-9]{32}")
MEDIA = {".mp4":"video/mp4",".mov":"video/quicktime",".mkv":"video/x-matroska",".webm":"video/webm",".m4v":"video/mp4"}


def atomic(path, value):
    pending_file = path.with_suffix(".tmp")
    pending_file.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    pending_file.replace(path)


def run(job, source, options):
    global pending
    status_path = job / "status.json"

    def update(progress, message):
        atomic(status_path, {"state":"running","progress":progress,"message":message})
    try:
        update(0, "Opening source")
        result = analyze(source, options, update)
        atomic(job / "timeline.json", result)
        atomic(status_path, {"state":"done","progress":1,"message":"Timeline ready"})
    except Exception as exc:
        atomic(status_path, {"state":"error","progress":0,"message":str(exc)[:900]})
    finally:
        with PERMIT:
            pending -= 1



@app.middleware("http")
async def restrict_browser_writes(request: Request, call_next):
    origin = request.headers.get("origin")
    if (request.method == "POST" and request.url.path.startswith("/api/") and origin
            and origin != f"{request.url.scheme}://{request.headers.get('host')}"):
        return JSONResponse({"detail":"Use the Football Studio page on the same origin."}, status_code=403)
    return await call_next(request)


@app.post("/api/llm/models")
def llm_models(provider: Provider):
    try:
        return {"models":list_models(provider)}
    except ProviderError as exc:
        raise HTTPException(502,str(exc)) from exc


@app.post("/api/llm/report")
def llm_report(options: ReportRequest):
    try:
        return write_report(options)
    except ProviderError as exc:
        raise HTTPException(502,str(exc)) from exc



@app.get("/api/health")
def health():
    return {"ok":True,"detector":"YOLO" if os.environ.get("FOOTBALL_YOLO_MODEL") else "HOG"}


@app.post("/api/jobs", status_code=202)
def submit(file: UploadFile = File(...), options: str = Form("{}")):
    global pending
    try:
        config = json.loads(options)
        if not isinstance(config, dict):
            raise ValueError("Options must be a JSON object.")
        if "teams" in config:
            teams = config["teams"]
            if len(teams) != 2 or any(
                t.get("id") != expected or not isinstance(t.get("name"), str)
                or len(t["name"]) > 80 or not re.fullmatch(r"#[a-fA-F0-9]{6}", t.get("color",""))
                for t,expected in zip(teams,("a","b"))
            ):
                raise ValueError("Provide two valid teams.")
        if not math.isfinite(float(config.get("sampleHz",6))):
            raise ValueError("Invalid sample rate.")
    except (ValueError,TypeError,AttributeError,KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc
    original = Path((file.filename or "Recording").replace("\\","/")).name
    extension = Path(original).suffix.lower()
    if extension not in MEDIA:
        raise HTTPException(415, "Choose an MP4, MOV, M4V, WebM, or MKV recording.")
    if file.size is not None and file.size > LIMIT:
        raise HTTPException(413, "Recording exceeds the configured upload limit.")
    with PERMIT:
        if pending >= MAX_PENDING:
            raise HTTPException(429, "Wait for a running analysis to finish.")
        pending += 1
    identifier = uuid4().hex
    job = JOBS / identifier
    source = job / ("source" + extension)
    try:
        job.mkdir(parents=True)
        config["title"] = str(config.get("title") or Path(original).stem)[:140]
        size = 0
        with source.open("xb") as target:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > LIMIT:
                    raise HTTPException(413, "Recording exceeds the configured upload limit.")
                target.write(chunk)
        atomic(job / "status.json", {"state":"queued","progress":0,"message":"Queued"})
        WORKER.submit(run, job, source, config)
    except Exception:
        if source.exists():
            source.unlink()
        with PERMIT:
            pending -= 1
        raise
    return {"id":identifier}


def job_file(identifier, filename):
    if not JOB_ID.fullmatch(identifier):
        raise HTTPException(404)
    path = JOBS / identifier / filename
    if not path.is_file():
        raise HTTPException(404)
    return path


@app.get("/api/jobs/{identifier}")
def status(identifier:str):
    path = job_file(identifier, "status.json")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/jobs/{identifier}/timeline")
def timeline(identifier:str):
    return FileResponse(job_file(identifier, "timeline.json"), media_type="application/json")


DIST = ROOT / "dist"
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="studio")
