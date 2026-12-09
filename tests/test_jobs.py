"""Persistent job lifecycle: deterministic states, retry and restart recovery."""
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from backend.config import Settings
from backend.errors import StaleAttempt
from backend.jobs import (FileJobRepository, Job, JobService, JobState,
                          UnreadableJobRecord)


def settings(directory: str) -> Settings:
    return Settings.from_env(root=Path(directory), env={
        "FOOTBALL_RETENTION_HOURS": "1",
        "FOOTBALL_MAX_PENDING": "3",
    })


class JobStateTests(unittest.TestCase):
    def test_illegal_transitions_are_rejected(self):
        job = Job.new("a" * 32, {"filename": "match.mp4"}, {})
        self.assertEqual(job.state, JobState.QUEUED)
        with self.assertRaises(ValueError):
            job.transition(JobState.DONE, "not running")
        job.transition(JobState.RUNNING, "Running", 0.1)
        job.transition(JobState.DONE, "Ready", 1.0)
        with self.assertRaises(ValueError):
            job.transition(JobState.RUNNING, "again")

    def test_status_is_json_safe(self):
        job = Job.new("b" * 32, {"filename": "match.mp4"}, {"offset": 0})
        status = job.status()
        json.dumps(status)
        self.assertEqual(status["state"], "queued")
        self.assertEqual(status["attempts"], 1)


class RepositoryTests(unittest.TestCase):
    def test_save_load_and_list_survive_a_new_repository_instance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            repository = FileJobRepository(root)
            first = Job.new("a" * 32, {"filename": "one.mp4"}, {})
            second = Job.new("b" * 32, {"filename": "two.mp4"}, {})
            repository.save(first)
            repository.save(second)
            loaded = FileJobRepository(root)
            self.assertEqual(loaded.load(first.id).source["filename"], "one.mp4")
            self.assertEqual({job.id for job in loaded.list()}, {first.id, second.id})
            self.assertIsNone(loaded.load("c" * 32))
            loaded.delete(first.id)
            self.assertIsNone(loaded.load(first.id))

    def test_concurrent_reads_never_observe_a_torn_record(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = FileJobRepository(Path(directory) / "data")
            job = Job.new("d" * 32, {"filename": "race.mp4"}, {})
            repository.save(job)
            errors = []
            stop = threading.Event()
            deadline = time.time() + 0.4

            def writer():
                try:
                    i = 0
                    while not stop.is_set() and time.time() < deadline:
                        job.progress = (i % 100) / 100
                        job.message = f"frame {i}"
                        repository.save(job)
                        i += 1
                except BaseException as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            def reader():
                try:
                    while not stop.is_set() and time.time() < deadline:
                        loaded = repository.load(job.id)
                        if loaded is None or loaded.id != job.id:
                            errors.append(AssertionError("job record vanished mid-replace"))
                            return
                        if [item.id for item in repository.list()] != [job.id]:
                            errors.append(AssertionError("unexpected listing during replace"))
                            return
                except BaseException as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            threads = [threading.Thread(target=writer),
                       threading.Thread(target=reader),
                       threading.Thread(target=reader)]
            for thread in threads:
                thread.start()
            time.sleep(0.5)
            stop.set()
            for thread in threads:
                thread.join(5)
            self.assertEqual(errors, [])
            self.assertEqual(repository.load(job.id).id, job.id)


class ServiceTests(unittest.TestCase):
    def service(self, directory: str, repository=None) -> JobService:
        return JobService(repository or FileJobRepository(Path(directory) / "data"),
                           settings(directory))

    def test_lifecycle_from_queue_to_done(self):
        with tempfile.TemporaryDirectory() as directory:
            service = self.service(directory)
            job = service.create({"filename": "match.mp4", "sha256": "a" * 64}, {"offset": 0})
            self.assertEqual(service.pending(), 1)
            service.start(job.id)
            service.update(job.id, 0.4, "Analyzing")
            self.assertEqual(service.get(job.id).progress, 0.4)
            service.finish(job.id)
            finished = service.get(job.id)
            self.assertEqual(finished.state, JobState.DONE)
            self.assertEqual(finished.progress, 1.0)
            self.assertEqual(service.pending(), 0)

    def test_cancel_is_terminal_and_finish_is_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            service = self.service(directory)
            job = service.start(service.create({"filename": "match.mp4"}, {}).id)
            cancelled = service.cancel(job.id)
            self.assertEqual(cancelled.state, JobState.CANCELLED)
            self.assertTrue(cancelled.cancel_requested)
            service.finish(job.id)
            self.assertEqual(service.get(job.id).state, JobState.CANCELLED)

    def test_retry_only_for_terminal_jobs_and_increments_attempts(self):
        with tempfile.TemporaryDirectory() as directory:
            service = self.service(directory)
            job = service.create({"filename": "match.mp4"}, {})
            with self.assertRaises(ValueError):
                service.retry(job.id)
            service.start(job.id)
            service.fail(job.id, "decoder failed")
            retried = service.retry(job.id)
            self.assertEqual(retried.state, JobState.QUEUED)
            self.assertEqual(retried.attempts, 2)
            self.assertIsNone(retried.error)
            self.assertEqual(retried.progress, 0.0)

    def test_an_old_attempt_cannot_change_a_retried_job(self):
        with tempfile.TemporaryDirectory() as directory:
            service = self.service(directory)
            job = service.start(service.create({"filename": "match.mp4"}, {}).id)
            service.cancel(job.id)
            retried = service.retry(job.id)
            with self.assertRaises(StaleAttempt):
                service.finish(job.id, attempt=1)
            self.assertEqual(service.get(job.id).state, JobState.QUEUED)
            service.start(job.id, attempt=retried.attempts)
            service.finish(job.id, attempt=retried.attempts)
            self.assertEqual(service.get(job.id).state, JobState.DONE)

    def test_recovery_marks_orphaned_running_jobs_interrupted(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = FileJobRepository(Path(directory) / "data")
            service = self.service(directory, repository)
            running = service.start(service.create({"filename": "a.mp4"}, {}).id)
            queued = service.create({"filename": "b.mp4"}, {})
            restarted = self.service(directory, FileJobRepository(Path(directory) / "data"))
            result = restarted.recover()
            self.assertEqual(result, {"interrupted": 1, "queued": 1})
            self.assertEqual(restarted.get(running.id).state, JobState.INTERRUPTED)
            self.assertEqual(restarted.get(queued.id).state, JobState.QUEUED)

    def test_cleanup_only_removes_terminal_jobs_past_retention(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = FileJobRepository(Path(directory) / "data")
            service = self.service(directory, repository)
            old = service.finish(service.start(service.create({"filename": "old.mp4"}, {}).id).id)
            active = service.start(service.create({"filename": "active.mp4"}, {}).id)
            old.updated_at = time.time() - 7200
            repository.save(old)
            removed = service.cleanup(now=time.time())
            self.assertEqual(removed, [old.id])
            self.assertIsNone(repository.load(old.id))
            self.assertEqual(repository.load(active.id).state, JobState.RUNNING)

    def test_corrupt_job_record_fails_loudly(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = FileJobRepository(Path(directory) / "data")
            path = repository.path("a" * 32)
            path.mkdir(parents=True)
            (path / "job.json").write_text("{not json", encoding="utf-8")
            with self.assertRaises(UnreadableJobRecord):
                repository.load("a" * 32)


if __name__ == "__main__":
    unittest.main()
