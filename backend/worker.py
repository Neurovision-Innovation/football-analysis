"""Single-worker analysis executor with durable cancellation.

The executor owns threads; the job service owns state. A cancellation request
sets the shared event first and then records the cancelled state, so a worker
finishing at the same moment cannot overwrite the user's decision.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from typing import Callable

from .errors import AnalysisCancelled, StaleAttempt
from .jobs import JobService
from .storage import atomic_json


class AnalysisWorker:
    def __init__(self, service: JobService, analyzer: Callable, max_workers: int = 1):
        self.service = service
        self.analyzer = analyzer
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.lock = Lock()
        self.events: dict[str, Event] = {}
        self.futures = {}

    def submit(self, identifier: str, source: Path | None, prepare: Callable | None = None):
        if source is None and prepare is None:
            raise ValueError("A job needs a source file or a prepare callback.")
        attempt = self.service.get(identifier).attempts
        event = Event()
        with self.lock:
            self.events[identifier] = event
        future = self.executor.submit(
            self._run, identifier, attempt, Path(source) if source is not None else None,
            event, prepare)
        with self.lock:
            self.futures[identifier] = future
        return future

    def _owns(self, identifier: str, event: Event) -> bool:
        with self.lock:
            return self.events.get(identifier) is event

    def _run(self, identifier: str, attempt: int, source: Path | None, event: Event,
             prepare: Callable | None) -> None:
        try:
            job = self.service.start(identifier, attempt)
            if event.is_set():
                raise AnalysisCancelled()

            def report(progress: float, message: str) -> None:
                if event.is_set():
                    raise AnalysisCancelled()
                self.service.update(identifier, progress, message, attempt)

            path = source
            analysis_report = report
            if prepare is not None:
                prepared = prepare(job, report, event.is_set)
                if isinstance(prepared, dict):
                    updates = dict(prepared)
                    if "path" not in updates:
                        raise ValueError("The prepare callback did not return a source path.")
                    path = Path(updates["path"])
                    updates["path"] = str(path)
                else:
                    path = Path(prepared)
                    updates = {"path": str(path)}
                self.service.attach_source(identifier, updates, attempt)
                if event.is_set():
                    raise AnalysisCancelled()
                analysis_report = lambda progress, message: report(
                    0.15 + 0.85 * float(progress), message)

            result = self.analyzer(path, job.options, analysis_report,
                                   should_cancel=event.is_set)
            if event.is_set():
                raise AnalysisCancelled()
            atomic_json(self.service.repository.path(identifier) / "timeline.json", result)
            self.service.finish(identifier, attempt)
        except StaleAttempt:
            return
        except AnalysisCancelled:
            if self._owns(identifier, event):
                try:
                    self.service.cancel(identifier, attempt)
                except StaleAttempt:
                    pass
        except Exception as exc:  # noqa: BLE001 - the boundary records every failure
            if self._owns(identifier, event):
                try:
                    self.service.fail(identifier, str(exc), attempt)
                except StaleAttempt:
                    pass
        finally:
            with self.lock:
                if self.events.get(identifier) is event:
                    self.events.pop(identifier, None)

    def cancel(self, identifier: str):
        with self.lock:
            event = self.events.get(identifier)
        if event is not None:
            event.set()
        try:
            return self.service.cancel(identifier)
        except KeyError:
            return None

    def wait(self, identifier: str, timeout: float | None = None) -> None:
        with self.lock:
            future = self.futures.get(identifier)
        if future is not None:
            future.result(timeout=timeout)

    def shutdown(self, wait: bool = True) -> None:
        self.executor.shutdown(wait=wait, cancel_futures=False)
