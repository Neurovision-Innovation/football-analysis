"""The worker owns execution; cancellation and failures are durable."""
import tempfile
import time
import unittest
from pathlib import Path

from backend.analysis import analyze
from backend.config import Settings
from backend.errors import AnalysisCancelled
from backend.jobs import FileJobRepository, JobService, JobState
from backend.worker import AnalysisWorker

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "synthetic.mp4"


def service_for(directory: str) -> JobService:
    settings = Settings.from_env(root=Path(directory), env={})
    return JobService(FileJobRepository(settings.data_dir / "jobs"), settings)


def wait_for(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not reached before the timeout")


class WorkerTests(unittest.TestCase):
    def test_worker_runs_a_job_and_writes_a_timeline(self):
        with tempfile.TemporaryDirectory() as directory:
            service = service_for(directory)
            job = service.create({"filename": "match.mp4"}, {"offset": 0})

            def analyzer(source, options, report, should_cancel=None):
                report(0.5, "half")
                self.assertEqual(options["offset"], 0)
                return {"schema": "neurovision.football-timeline", "version": 2}

            worker = AnalysisWorker(service, analyzer)
            try:
                worker.submit(job.id, Path("match.mp4"))
                worker.wait(job.id, timeout=5)
            finally:
                worker.shutdown()
            finished = service.get(job.id)
            self.assertEqual(finished.state, JobState.DONE)
            timeline = service.repository.path(job.id) / "timeline.json"
            self.assertTrue(timeline.is_file())

    def test_cancel_stops_the_analyzer_and_keeps_the_cancelled_state(self):
        with tempfile.TemporaryDirectory() as directory:
            service = service_for(directory)
            job = service.create({"filename": "match.mp4"}, {})

            def analyzer(source, options, report, should_cancel=None):
                report(0.1, "started")
                while not should_cancel():
                    time.sleep(0.01)
                raise AnalysisCancelled()

            worker = AnalysisWorker(service, analyzer)
            try:
                worker.submit(job.id, Path("match.mp4"))
                wait_for(lambda: service.get(job.id).state is JobState.RUNNING)
                worker.cancel(job.id)
                worker.wait(job.id, timeout=5)
            finally:
                worker.shutdown()
            self.assertEqual(service.get(job.id).state, JobState.CANCELLED)

    def test_analyzer_failure_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            service = service_for(directory)
            job = service.create({"filename": "match.mp4"}, {})

            def analyzer(source, options, report, should_cancel=None):
                raise RuntimeError("decoder failed")

            worker = AnalysisWorker(service, analyzer)
            try:
                worker.submit(job.id, Path("match.mp4"))
                worker.wait(job.id, timeout=5)
            finally:
                worker.shutdown()
            failed = service.get(job.id)
            self.assertEqual(failed.state, JobState.ERROR)
            self.assertIn("decoder failed", failed.error)

    def test_real_analyzer_honours_the_cancellation_hook(self):
        with self.assertRaises(AnalysisCancelled):
            analyze(FIXTURE, {}, lambda *_: None, should_cancel=lambda: True)

    def test_recovered_job_can_be_retried_and_run(self):
        with tempfile.TemporaryDirectory() as directory:
            service = service_for(directory)
            job = service.start(service.create({"filename": "match.mp4"}, {}).id)
            restarted = service_for(directory)
            self.assertEqual(restarted.recover()["interrupted"], 1)
            retried = restarted.retry(job.id)
            worker = AnalysisWorker(restarted, lambda *args, **kwargs: {"ok": True})
            try:
                worker.submit(retried.id, Path("match.mp4"))
                worker.wait(retried.id, timeout=5)
            finally:
                worker.shutdown()
            self.assertEqual(restarted.get(job.id).state, JobState.DONE)


if __name__ == "__main__":
    unittest.main()
