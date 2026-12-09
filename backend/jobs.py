"""Persistent analysis jobs.

A job is the durable record of one analysis attempt. The worker owns execution;
this module owns legal state changes, persistence and retention. The repository
is an interface so a database-backed implementation can replace the file store
without touching the API or the worker.
"""
from dataclasses import dataclass, field
from enum import Enum
import json
import re
import shutil
import time
from pathlib import Path
from threading import RLock
from typing import Any, Protocol
from uuid import uuid4

from .config import Settings
from .errors import StaleAttempt

IDENTIFIER = re.compile(r"[a-f0-9]{32}")

# Windows can transiently report a just-replaced or just-deleted file as
# missing or locked while an antivirus/indexer holds a share. A short bounded
# retry turns those into ordinary reads instead of spurious 404s.
READ_ATTEMPTS = 6
READ_DELAY = 0.01
WRITE_ATTEMPTS = 6
WRITE_DELAY = 0.01


class UnreadableJobRecord(ValueError):
    """A stored job record exists but cannot be decoded."""



class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


TERMINAL = frozenset({JobState.DONE, JobState.ERROR, JobState.CANCELLED, JobState.INTERRUPTED})
ALLOWED = {
    JobState.QUEUED: frozenset({JobState.RUNNING, JobState.ERROR, JobState.CANCELLED}),
    JobState.RUNNING: frozenset({JobState.DONE, JobState.ERROR, JobState.CANCELLED, JobState.INTERRUPTED}),
    JobState.INTERRUPTED: frozenset({JobState.QUEUED}),
    JobState.ERROR: frozenset({JobState.QUEUED}),
    JobState.CANCELLED: frozenset({JobState.QUEUED}),
    JobState.DONE: frozenset(),
}


def _clamp(progress: float) -> float:
    try:
        value = float(progress)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, value))


@dataclass
class Job:
    id: str
    state: JobState
    source: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)
    progress: float = 0.0
    message: str = "Queued"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    attempts: int = 1
    cancel_requested: bool = False
    error: str | None = None

    @classmethod
    def new(cls, identifier: str, source: dict, options: dict) -> "Job":
        if not IDENTIFIER.fullmatch(identifier):
            raise ValueError("Invalid job identifier.")
        return cls(id=identifier, state=JobState.QUEUED, source=dict(source), options=dict(options))

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL

    @property
    def can_retry(self) -> bool:
        return self.state in {JobState.ERROR, JobState.CANCELLED, JobState.INTERRUPTED}

    def transition(self, state: JobState, message: str, progress: float | None = None) -> None:
        state = JobState(state)
        if state not in ALLOWED[self.state]:
            raise ValueError(f"Cannot move job from {self.state.value} to {state.value}.")
        self.state = state
        self.message = str(message)[:900]
        self.progress = 1.0 if state is JobState.DONE else _clamp(
            self.progress if progress is None else progress)
        self.updated_at = time.time()

    def status(self) -> dict:
        return {
            "id": self.id,
            "state": self.state.value,
            "progress": self.progress,
            "message": self.message,
            "attempts": self.attempts,
            "cancel_requested": self.cancel_requested,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def to_dict(self) -> dict:
        return {**self.status(), "source": self.source, "options": self.options}

    @classmethod
    def from_dict(cls, value: dict) -> "Job":
        try:
            state = JobState(value["state"])
        except (KeyError, ValueError) as exc:
            raise ValueError("Stored job has an unknown state.") from exc
        return cls(
            id=str(value["id"]),
            state=state,
            source=dict(value.get("source") or {}),
            options=dict(value.get("options") or {}),
            progress=_clamp(value.get("progress", 0)),
            message=str(value.get("message", "")),
            created_at=float(value.get("created_at", time.time())),
            updated_at=float(value.get("updated_at", time.time())),
            attempts=max(1, int(value.get("attempts", 1))),
            cancel_requested=bool(value.get("cancel_requested", False)),
            error=value.get("error") if isinstance(value.get("error"), str) else None,
        )


class JobRepository(Protocol):
    def load(self, identifier: str) -> Job | None: ...
    def save(self, job: Job) -> None: ...
    def list(self) -> list[Job]: ...
    def delete(self, identifier: str) -> None: ...
    def path(self, identifier: str) -> Path: ...


class FileJobRepository:
    """One directory per job with an atomically replaced `job.json`."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # Serialise readers and writers in this process. save() replaces the
        # record atomically; the lock also keeps list() from scanning while a
        # replace is in flight.
        self.lock = RLock()

    def path(self, identifier: str) -> Path:
        if not IDENTIFIER.fullmatch(str(identifier)):
            raise ValueError("Invalid job identifier.")
        return self.root / identifier

    def load(self, identifier: str) -> Job | None:
        path = self.path(identifier) / "job.json"
        with self.lock:
            for attempt in range(READ_ATTEMPTS):
                try:
                    text = path.read_text(encoding="utf-8")
                    break
                except FileNotFoundError:
                    if attempt + 1 < READ_ATTEMPTS:
                        time.sleep(READ_DELAY)
                        continue
                    return None
                except PermissionError as exc:
                    if attempt + 1 < READ_ATTEMPTS:
                        time.sleep(READ_DELAY)
                        continue
                    raise UnreadableJobRecord(
                        f"Job {identifier} has an unreadable record.") from exc
                except (OSError, UnicodeError) as exc:
                    raise UnreadableJobRecord(
                        f"Job {identifier} has an unreadable record.") from exc
            else:  # pragma: no cover - the loop always returns or raises
                return None
            try:
                return Job.from_dict(json.loads(text))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise UnreadableJobRecord(
                    f"Job {identifier} has an unreadable record.") from exc

    def save(self, job: Job) -> None:
        directory = self.path(job.id)
        payload = json.dumps(job.to_dict(), ensure_ascii=False, allow_nan=False)
        with self.lock:
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / "job.json"
            # A unique temporary name keeps concurrent save() calls from
            # clobbering each other's staging file.
            temporary = directory / f"job.{uuid4().hex}.tmp"
            try:
                temporary.write_text(payload, encoding="utf-8")
                for attempt in range(WRITE_ATTEMPTS):
                    try:
                        temporary.replace(target)
                        break
                    except FileNotFoundError:
                        if attempt + 1 >= WRITE_ATTEMPTS:
                            raise
                        directory.mkdir(parents=True, exist_ok=True)
                        temporary.write_text(payload, encoding="utf-8")
                    except PermissionError:
                        if attempt + 1 >= WRITE_ATTEMPTS:
                            raise
                        time.sleep(WRITE_DELAY)
            finally:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def list(self) -> list[Job]:
        jobs = []
        with self.lock:
            for directory in self.root.iterdir():
                if not directory.is_dir() or not IDENTIFIER.fullmatch(directory.name):
                    continue
                try:
                    job = self.load(directory.name)
                except UnreadableJobRecord:
                    # One damaged record must not hide the rest of the queue.
                    continue
                if job is not None:
                    jobs.append(job)
        return sorted(jobs, key=lambda job: job.created_at, reverse=True)

    def delete(self, identifier: str) -> None:
        with self.lock:
            shutil.rmtree(self.path(identifier), ignore_errors=True)


class JobService:
    """Transactional state changes over a repository."""

    def __init__(self, repository: JobRepository, settings: Settings):
        self.repository = repository
        self.settings = settings
        self.lock = RLock()

    def create(self, source: dict, options: dict) -> Job:
        return self._save(Job.new(uuid4().hex, source, options))

    def get(self, identifier: str) -> Job:
        with self.lock:
            job = self.repository.load(identifier)
            if job is None:
                raise KeyError(identifier)
            return job

    def all_jobs(self) -> list:
        with self.lock:
            return self.repository.list()

    def _save(self, job: Job) -> Job:
        with self.lock:
            self.repository.save(job)
            return job

    @staticmethod
    def _current(job: Job, attempt: int | None) -> Job:
        if attempt is not None and job.attempts != attempt:
            raise StaleAttempt(f"Job {job.id} moved to attempt {job.attempts}.")
        return job

    def start(self, identifier: str, attempt: int | None = None) -> Job:
        with self.lock:
            job = self._current(self.get(identifier), attempt)
            job.transition(JobState.RUNNING, "Running", 0)
            return self._save(job)

    def attach_source(self, identifier: str, updates: dict, attempt: int | None = None) -> Job:
        with self.lock:
            job = self._current(self.get(identifier), attempt)
            job.source.update(dict(updates))
            job.updated_at = time.time()
            return self._save(job)

    def update(self, identifier: str, progress: float, message: str,
               attempt: int | None = None) -> Job:
        with self.lock:
            job = self._current(self.get(identifier), attempt)
            if job.state is not JobState.RUNNING:
                return job
            job.progress = _clamp(progress)
            job.message = str(message)[:900]
            job.updated_at = time.time()
            return self._save(job)

    def finish(self, identifier: str, attempt: int | None = None) -> Job:
        with self.lock:
            job = self._current(self.get(identifier), attempt)
            if job.state in {JobState.CANCELLED, JobState.DONE}:
                return job
            job.error = None
            job.transition(JobState.DONE, "Timeline ready", 1)
            return self._save(job)

    def fail(self, identifier: str, message: str, attempt: int | None = None) -> Job:
        with self.lock:
            job = self._current(self.get(identifier), attempt)
            if job.state in {JobState.CANCELLED, JobState.DONE}:
                return job
            job.error = str(message)[:900]
            job.transition(JobState.ERROR, job.error, 0)
            return self._save(job)

    def cancel(self, identifier: str, attempt: int | None = None) -> Job:
        with self.lock:
            job = self._current(self.get(identifier), attempt)
            if job.state in TERMINAL:
                return job
            job.cancel_requested = True
            job.transition(JobState.CANCELLED, "Cancelled by user", job.progress)
            return self._save(job)

    def retry(self, identifier: str) -> Job:
        with self.lock:
            job = self.get(identifier)
            if not job.can_retry:
                raise ValueError("Only a failed, cancelled or interrupted job can be retried.")
            job.attempts += 1
            job.progress = 0.0
            job.error = None
            job.cancel_requested = False
            job.transition(JobState.QUEUED, "Queued for retry", 0)
            return self._save(job)

    def recover(self) -> dict[str, int]:
        interrupted = queued = 0
        with self.lock:
            for job in self.repository.list():
                if job.state is JobState.RUNNING:
                    job.cancel_requested = False
                    job.transition(JobState.INTERRUPTED,
                                   "Analysis was interrupted by a server restart. Retry to run it again.",
                                   job.progress)
                    self.repository.save(job)
                    interrupted += 1
                elif job.state is JobState.QUEUED:
                    queued += 1
        return {"interrupted": interrupted, "queued": queued}

    def cleanup(self, now: float | None = None) -> list[str]:
        cutoff = (time.time() if now is None else float(now)) - self.settings.retention_hours * 3600
        removed = []
        with self.lock:
            for job in self.repository.list():
                if job.state in TERMINAL and job.updated_at < cutoff:
                    self.repository.delete(job.id)
                    removed.append(job.id)
        return removed

    def pending(self) -> int:
        with self.lock:
            return sum(1 for job in self.repository.list()
                       if job.state in {JobState.QUEUED, JobState.RUNNING})

    def queued(self) -> list[Job]:
        with self.lock:
            return [job for job in self.repository.list() if job.state is JobState.QUEUED]
