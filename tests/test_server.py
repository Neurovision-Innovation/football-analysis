"""HTTP contracts over a temporary workspace and a fake analyzer."""
import hashlib
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.llm import ProviderError
from backend.llm_registry import ProviderEntry, ProviderRegistry
from backend.server import create_app


def wait_for(client, identifier, states, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(f"/api/jobs/{identifier}")
        if response.status_code == 200 and response.json()["state"] in states:
            return response.json()
        time.sleep(0.01)
    raise AssertionError(f"job {identifier} did not reach {states}")


def fake_analyzer(source, options, report, should_cancel=None):
    report(0.5, "half")
    return {
        "schema": "neurovision.football-timeline",
        "version": 2,
        "title": options.get("title", "Test"),
        "source": {"size": [1280, 720], "sha256": "a" * 64},
        "pitch": [105, 68],
        "teams": [],
        "actors": {},
        "segments": [{"id": "match", "title": "Full source", "start": 0, "end": 1000,
                      "frames": [], "cues": []}],
    }


class ServerTests(unittest.TestCase):
    def app(self, directory, analyzer=fake_analyzer, **env):
        settings = Settings.from_env(root=Path(directory), env={
            "FOOTBALL_API_BYTES": "65536",
            "FOOTBALL_CHUNK_BYTES": "65536",
            **env,
        })
        return create_app(settings, analyzer=analyzer)

    def test_calibration_suggest_accepts_a_frame_and_reports_low_confidence(self):
        import base64
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                canvas = np.full((120, 160, 3), 30, dtype=np.uint8)
                ok, encoded = cv2.imencode(".png", canvas)
                self.assertTrue(ok)
                response = client.post("/api/calibration/suggest", json={
                    "image": "data:image/png;base64," + base64.b64encode(encoded).decode(),
                    "pitch": [105, 68],
                })
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["method"], "none")
                self.assertEqual(body["confidence"], 0.0)
                self.assertIsNone(body["corners"])
                self.assertTrue(body["warnings"])

    def test_calibration_suggest_rejects_a_bad_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                response = client.post("/api/calibration/suggest", json={
                    "image": "not-a-data-url", "pitch": [105, 68]})
                self.assertEqual(response.status_code, 422)

    def test_local_import_accepts_footage_inside_the_data_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.app(directory)
            data = Path(app.state.settings.data_dir)
            source = data / "match.mp4"
            source.write_bytes(b"local-footage")
            with TestClient(app) as client:
                response = client.post("/api/jobs/local", json={
                    "path": "match.mp4", "options": {"title": "Local match"}})
                self.assertEqual(response.status_code, 202)
                job = wait_for(client, response.json()["id"], {"done"})
                self.assertEqual(job["state"], "done")
                stored = client.get(f"/api/jobs/{job['id']}/source")
                self.assertEqual(stored.status_code, 200)
                self.assertEqual(stored.content, b"local-footage")
                timeline = client.get(f"/api/jobs/{job['id']}/timeline")
                self.assertEqual(timeline.status_code, 200)

    def test_local_import_rejects_paths_outside_the_data_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                response = client.post("/api/jobs/local", json={
                    "path": "../outside.mp4", "options": {}})
                self.assertEqual(response.status_code, 403)

    def test_status_survives_concurrent_job_record_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.app(directory)
            with TestClient(app) as client:
                job = app.state.service.create({"filename": "race.mp4"}, {})
                stop = threading.Event()
                failures = []

                def writer():
                    try:
                        index = 0
                        while not stop.is_set():
                            job.progress = (index % 100) / 100
                            job.message = f"frame {index}"
                            app.state.repository.save(job)
                            index += 1
                    except BaseException as exc:  # pragma: no cover - failure path
                        failures.append(exc)

                thread = threading.Thread(target=writer)
                thread.start()
                try:
                    for _ in range(120):
                        status = client.get(f"/api/jobs/{job.id}")
                        self.assertEqual(status.status_code, 200)
                        listing = client.get("/api/jobs")
                        self.assertEqual(listing.status_code, 200)
                        self.assertIn(job.id, {row["id"] for row in listing.json()["jobs"]})
                finally:
                    stop.set()
                    thread.join(5)
                self.assertEqual(failures, [])

    def test_a_corrupt_record_is_not_reported_as_a_missing_job(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.app(directory)
            with TestClient(app) as client:
                identifier = "a" * 32
                path = Path(app.state.settings.data_dir) / "jobs" / identifier
                path.mkdir(parents=True)
                (path / "job.json").write_text("{not json", encoding="utf-8")
                response = client.get(f"/api/jobs/{identifier}")
                self.assertEqual(response.status_code, 503)
                self.assertIn("unreadable", response.json()["detail"])

    def test_local_import_rejects_a_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                response = client.post("/api/jobs/local", json={
                    "path": "missing.mp4", "options": {}})
                self.assertEqual(response.status_code, 404)

    def test_health_reports_the_local_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                body = client.get("/api/health").json()
                self.assertTrue(body["ok"])
                self.assertIn("storage", body)
                self.assertEqual(body["limits"]["max_pending"], 3)

    def test_health_reports_llm_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.app(directory, FOOTBALL_LLM_PROVIDER="airllm",
                           FOOTBALL_AIRLLM_MODEL="Qwen/Qwen3-4B-Instruct")
            with TestClient(app) as client:
                body = client.get("/api/health").json()
                self.assertEqual(body["llm_provider"], "airllm")
                self.assertEqual(body["airllm_model"], "Qwen/Qwen3-4B-Instruct")

    def test_health_reports_http_proxy_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                body = client.get("/api/health").json()
                self.assertEqual(body["llm_provider"], "http-proxy")
                self.assertIsNone(body["airllm_model"])

    def test_veo_job_downloads_a_source_and_runs_the_analyzer(self):
        def fake_download(url, target, *, limit, report, should_cancel):
            report(0.5, "downloading")
            Path(target).write_bytes(b"veo-video")
            return {"id": "match-abc", "title": "Veo match", "duration": 12.0,
                    "size": 9, "content_type": "video/mp4"}

        with tempfile.TemporaryDirectory() as directory:
            with patch("backend.veo.download", side_effect=fake_download) as download:
                app = self.app(directory)
                with TestClient(app) as client:
                    response = client.post("/api/jobs/veo", json={
                        "url": "https://app.veo.co/matches/match-abc/",
                        "options": {"title": "Veo match"},
                    })
                    self.assertEqual(response.status_code, 202)
                    job = wait_for(client, response.json()["id"], {"done"})
                    source = Path(app.state.settings.data_dir) / "jobs" / job["id"] / "source.mp4"
                    self.assertEqual(source.read_bytes(), b"veo-video")
                    self.assertEqual(download.call_args.kwargs["limit"],
                                     app.state.settings.upload_limit)
                    stored = client.get(f"/api/jobs/{job['id']}").json()
                    self.assertEqual(stored["state"], "done")
                    served = client.get(f"/api/jobs/{job['id']}/source")
                    self.assertEqual(served.status_code, 200)
                    self.assertEqual(served.content, b"veo-video")
                    partial = client.get(f"/api/jobs/{job['id']}/source",
                                         headers={"Range": "bytes=0-3"})
                    self.assertEqual(partial.status_code, 206)
                    self.assertEqual(partial.content, b"veo-")

    def test_veo_endpoint_rejects_a_non_veo_url(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                response = client.post("/api/jobs/veo", json={
                    "url": "https://example.com/matches/abc", "options": {}})
                self.assertEqual(response.status_code, 422)

    def test_resumable_upload_completes_and_runs_the_analyzer(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.app(directory)
            with TestClient(app) as client:
                begun = client.post("/api/uploads", json={"filename": "match.mp4", "size": 10})
                self.assertEqual(begun.status_code, 202)
                identifier = begun.json()["id"]
                response = client.put(f"/api/uploads/{identifier}", content=b"hello",
                                      headers={"Content-Range": "bytes 0-4/10"})
                self.assertEqual(response.status_code, 200)
                response = client.put(f"/api/uploads/{identifier}", content=b"world",
                                      headers={"Content-Range": "bytes 5-9/10"})
                self.assertEqual(response.status_code, 200)
                completed = client.post(f"/api/uploads/{identifier}/complete",
                                        json={"options": {"title": "Uploaded"}})
                self.assertEqual(completed.status_code, 202)
                job = wait_for(client, completed.json()["id"], {"done"})
                self.assertEqual(job["state"], "done")
                timeline = client.get(f"/api/jobs/{job['id']}/timeline")
                self.assertEqual(timeline.status_code, 200)
                self.assertEqual(timeline.json()["schema"], "neurovision.football-timeline")
                source = Path(app.state.settings.data_dir) / "jobs" / job["id"] / "source.mp4"
                self.assertEqual(source.read_bytes(), b"helloworld")
                record = json.loads((source.parent / "job.json").read_text(encoding="utf-8"))
                self.assertRegex(record["source"]["fingerprint"]["digest"], r"^[a-f0-9]{64}$")
                self.assertEqual(record["source"]["sha256"],
                                 hashlib.sha256(b"helloworld").hexdigest())

    def test_wrong_upload_range_is_a_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                identifier = client.post("/api/uploads", json={
                    "filename": "match.mp4", "size": 8}).json()["id"]
                client.put(f"/api/uploads/{identifier}", content=b"abcd",
                           headers={"Content-Range": "bytes 0-3/8"})
                response = client.put(f"/api/uploads/{identifier}", content=b"abcd",
                                      headers={"Content-Range": "bytes 0-3/8"})
                self.assertEqual(response.status_code, 409)
                self.assertEqual(response.json()["detail"]["expected"], 4)

    def test_multipart_job_can_be_cancelled_and_retried(self):
        def blocking(source, options, report, should_cancel=None):
            report(0.1, "started")
            while not should_cancel():
                time.sleep(0.01)
            from backend.errors import AnalysisCancelled
            raise AnalysisCancelled()

        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory, analyzer=blocking)) as client:
                response = client.post("/api/jobs",
                                       files={"file": ("match.mp4", b"1234", "video/mp4")},
                                       data={"options": json.dumps({"title": "Blocking"})})
                self.assertEqual(response.status_code, 202)
                identifier = response.json()["id"]
                wait_for(client, identifier, {"running"})
                self.assertEqual(client.get(f"/api/jobs/{identifier}/timeline").status_code, 409)
                cancelled = client.post(f"/api/jobs/{identifier}/cancel")
                self.assertEqual(cancelled.status_code, 202)
                self.assertEqual(cancelled.json()["state"], "cancelled")
                retried = client.post(f"/api/jobs/{identifier}/retry")
                self.assertEqual(retried.status_code, 202)
                self.assertEqual(retried.json()["attempts"], 2)
                wait_for(client, identifier, {"running", "queued"})
                client.post(f"/api/jobs/{identifier}/cancel")

    def test_retry_with_a_missing_source_records_an_error_instead_of_queueing_forever(self):
        def failing(source, options, report, should_cancel=None):
            raise RuntimeError("decoder failed")

        with tempfile.TemporaryDirectory() as directory:
            app = self.app(directory, analyzer=failing)
            with TestClient(app) as client:
                response = client.post("/api/jobs",
                                       files={"file": ("match.mp4", b"1234", "video/mp4")},
                                       data={"options": "{}"})
                identifier = response.json()["id"]
                wait_for(client, identifier, {"error"})
                Path(app.state.service.get(identifier).source["path"]).unlink()
                retried = client.post(f"/api/jobs/{identifier}/retry")
                self.assertEqual(retried.status_code, 409)
                status = client.get(f"/api/jobs/{identifier}").json()
                self.assertEqual(status["state"], "error")
                self.assertIn("missing", status["error"])

    def test_completing_an_upload_does_not_double_count_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.app(directory, FOOTBALL_STORAGE_BYTES="2048")
            with TestClient(app) as client:
                payload = b"x" * 1024
                begun = client.post("/api/uploads", json={"filename": "match.mp4", "size": len(payload)})
                self.assertEqual(begun.status_code, 202)
                identifier = begun.json()["id"]
                response = client.put(f"/api/uploads/{identifier}", content=payload,
                                      headers={"Content-Range": f"bytes 0-{len(payload) - 1}/{len(payload)}"})
                self.assertEqual(response.status_code, 200)
                completed = client.post(f"/api/uploads/{identifier}/complete", json={"options": {}})
                self.assertEqual(completed.status_code, 202)
                wait_for(client, completed.json()["id"], {"done"})

    def test_terminal_delete_and_unknown_routes(self):
        gate = threading.Event()

        def gated(source, options, report, should_cancel=None):
            gate.wait(timeout=5)
            return fake_analyzer(source, options, report, should_cancel)

        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory, analyzer=gated)) as client:
                unknown = "f" * 32
                self.assertEqual(client.get(f"/api/jobs/{unknown}").status_code, 404)
                self.assertEqual(client.get("/api/jobs/../secret").status_code, 404)
                self.assertEqual(client.delete(f"/api/jobs/{unknown}").status_code, 404)
                response = client.post("/api/jobs",
                                       files={"file": ("match.mp4", b"1234", "video/mp4")},
                                       data={"options": "{}"})
                identifier = response.json()["id"]
                wait_for(client, identifier, {"running"})
                try:
                    self.assertEqual(client.delete(f"/api/jobs/{identifier}").status_code, 409)
                finally:
                    gate.set()
                wait_for(client, identifier, {"done"})
                self.assertEqual(client.delete(f"/api/jobs/{identifier}").status_code, 200)
                self.assertEqual(client.get(f"/api/jobs/{identifier}").status_code, 404)

    def test_request_body_limit_and_storage_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory, FOOTBALL_API_BYTES="256")) as client:
                response = client.post("/api/llm/models",
                                       content=b"x" * 512,
                                       headers={"Content-Type": "application/json"})
                self.assertEqual(response.status_code, 413)
            with TestClient(self.app(directory, FOOTBALL_STORAGE_BYTES="1")) as client:
                response = client.post("/api/uploads", json={"filename": "match.mp4", "size": 10})
                self.assertEqual(response.status_code, 507)

    def test_egress_denial_and_secret_redaction(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.app(directory)
            with TestClient(app) as client:
                response = client.post("/api/llm/report", json={
                    "provider": {"base_url": "http://169.254.169.254/v1", "api_key": "super-secret"},
                    "model": "test", "prompt": "Report",
                })
                self.assertEqual(response.status_code, 502)
            audit = (Path(app.state.settings.data_dir) / "audit.jsonl").read_text(encoding="utf-8")
            self.assertIn("llm.report", audit)
            self.assertNotIn("super-secret", audit)
            self.assertIn("[redacted]", audit)

    def test_cleanup_endpoint_only_reports_terminal_retention(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory, FOOTBALL_RETENTION_HOURS="1")) as client:
                response = client.post("/api/maintenance/cleanup")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["removed"], [])


if __name__ == "__main__":
    unittest.main()


def report_ok(_provider, _resource, _payload=None):
    """Fake OpenAI chat response for any provider."""
    content = json.dumps({"summary": "ok", "findings": [], "limitations": []})
    return {"choices": [{"message": {"content": content}}]}


class ProviderRoutingTests(unittest.TestCase):
    def app(self, directory, **env):
        settings = Settings.from_env(root=Path(directory), env={"FOOTBALL_API_BYTES": "65536", **env})
        return create_app(settings, analyzer=fake_analyzer)

    def put(self, client, identifier, **overrides):
        payload = {"label": "Local", "base_url": "http://127.0.0.1:8081/v1", "model": "m", **overrides}
        return client.put(f"/api/llm/providers/{identifier}", json=payload)

    def test_provider_round_trip_never_leaks_key_material(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                response = self.put(client, "local", api_key="sk-secret-abc")
                self.assertEqual(response.status_code, 200)
                body = json.dumps(response.json())
                self.assertNotIn("sk-secret-abc", body)
                self.assertNotIn("key_blob", body)
                listing = client.get("/api/llm/providers")
                self.assertEqual(listing.status_code, 200)
                text = json.dumps(listing.json())
                self.assertNotIn("sk-secret-abc", text)
                self.assertNotIn("key_blob", text)

    def test_auto_route_falls_through_quota_exhausted_provider(self):
        calls = []

        def fake(provider, resource, payload=None):
            calls.append(provider.base_url)
            if provider.base_url.endswith(":8081/v1"):
                raise ProviderError("Provider returned HTTP 429. Check the URL, model, key and quota.")
            return report_ok(provider, resource, payload)

        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                self.put(client, "p1", base_url="http://127.0.0.1:8081/v1", priority=10)
                self.put(client, "p2", base_url="http://127.0.0.1:8090/v1", priority=20)
                with patch("backend.llm.provider_json", fake):
                    response = client.post("/api/llm/report", json={
                        "provider": {"base_url": "http://127.0.0.1:9/v1", "api_key": ""},
                        "model": "m", "prompt": " analyse"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["served_by"]["id"], "p2")
                self.assertEqual(calls, ["http://127.0.0.1:8081/v1", "http://127.0.0.1:8090/v1"])
                states = {row["id"]: row["state"] for row in client.get("/api/llm/providers").json()["providers"]}
                self.assertEqual(states["p1"], "quota_exhausted")
                self.assertEqual(states["p2"], "ok")

    def test_quota_cooldown_expires(self):
        def fake(provider, resource, payload=None):
            return report_ok(provider, resource, payload)

        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                self.put(client, "p1", base_url="http://127.0.0.1:8081/v1")
                with patch("backend.llm.provider_json",
                           lambda p, r, payload=None: (_ for _ in ()).throw(
                               ProviderError("Provider returned HTTP 429."))):
                    client.post("/api/llm/report", json=self._report())
                registry = ProviderRegistry(self._settings(Path(directory)))
                entry = registry.load()[0]
                self.assertEqual(entry.state, "quota_exhausted")
                stale = entry.model_copy(update={"checked_at": time.time() - 3600})
                registry.replace_state(stale)
                with patch("backend.llm.provider_json", fake):
                    response = client.post("/api/llm/report", json=self._report())
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["served_by"]["id"], "p1")

    def test_explicit_provider_skips_the_chain(self):
        calls = []

        def fake(provider, resource, payload=None):
            calls.append(provider.base_url)
            raise ProviderError("Provider returned HTTP 402. Check the URL, model, key and quota.")

        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                self.put(client, "p1", base_url="http://127.0.0.1:8081/v1", priority=10)
                self.put(client, "p2", base_url="http://127.0.0.1:8090/v1", priority=20)
                with patch("backend.llm.provider_json", fake):
                    response = client.post("/api/llm/report", json={
                        "provider": {"base_url": "http://127.0.0.1:9/v1", "api_key": ""},
                        "model": "m", "prompt": "x", "provider_id": "p1"})
                self.assertEqual(response.status_code, 502)
                self.assertEqual(calls, ["http://127.0.0.1:8081/v1"])
                states = {row["id"]: row["state"] for row in client.get("/api/llm/providers").json()["providers"]}
                self.assertEqual(states["p2"], "new")

    def test_all_providers_failing_returns_the_last_error(self):
        def fake(provider, resource, payload=None):
            raise ProviderError("The Football Studio server could not reach the provider or the request timed out.")

        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                self.put(client, "p1", base_url="http://127.0.0.1:8081/v1")
                with patch("backend.llm.provider_json", fake):
                    response = client.post("/api/llm/report", json=self._report())
                self.assertEqual(response.status_code, 502)
                self.assertIn("could not reach", response.json()["detail"])

    def test_unknown_provider_id_is_not_found(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                response = client.post("/api/llm/report", json={
                    "provider": {"base_url": "http://127.0.0.1:9/v1", "api_key": ""},
                    "model": "m", "prompt": "x", "provider_id": "ghost"})
                self.assertEqual(response.status_code, 404)

    def test_delete_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                self.put(client, "p1")
                self.assertEqual(client.delete("/api/llm/providers/p1").status_code, 200)
                self.assertEqual(client.delete("/api/llm/providers/p1").status_code, 404)

    def _settings(self, root):
        return Settings.from_env(root=root, env={})

    def _report(self):
        return {"provider": {"base_url": "http://127.0.0.1:9/v1", "api_key": ""},
                "model": "m", "prompt": "x"}

    def test_unreadable_stored_key_does_not_break_the_chain(self):
        def fake(provider, resource, payload=None):
            return report_ok(provider, resource, payload)

        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                self.put(client, "p1", base_url="http://127.0.0.1:8081/v1", priority=10)
                self.put(client, "p2", base_url="http://127.0.0.1:8090/v1", priority=20)
                registry = ProviderRegistry(self._settings(Path(directory)))
                # Corrupt p1's blob directly on disk.
                raw = json.loads(registry.path.read_text(encoding="utf-8"))
                for row in raw["providers"]:
                    if row["id"] == "p1":
                        row["key_blob"] = "bm90LWRwYXBpLWJ5dGVz"
                registry.path.write_text(json.dumps(raw), encoding="utf-8")
                with patch("backend.llm.provider_json", fake):
                    response = client.post("/api/llm/report", json=self._report())
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["served_by"]["id"], "p2")
                states = {row["id"]: row["state"] for row in
                          client.get("/api/llm/providers").json()["providers"]}
                self.assertEqual(states["p1"], "error")

    def test_request_provider_is_the_final_fallback_after_chain_failures(self):
        def fake(provider, resource, payload=None):
            if provider.base_url == "http://127.0.0.1:9001/v1":
                return report_ok(provider, resource, payload)
            raise ProviderError("Provider returned HTTP 429. Check the URL, model and key.")

        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                self.put(client, "p1", base_url="http://127.0.0.1:8081/v1")
                with patch("backend.llm.provider_json", fake):
                    response = client.post("/api/llm/report", json={
                        "provider": {"base_url": "http://127.0.0.1:9001/v1", "api_key": "direct"},
                        "model": "m", "prompt": "x"})
                self.assertEqual(response.status_code, 200)
                self.assertNotIn("served_by", response.json())

    def test_models_endpoint_resolves_the_stored_key(self):
        captured = {}

        def fake(provider, resource, payload=None):
            captured["base"] = provider.base_url
            captured["key"] = provider.api_key.get_secret_value()
            return {"data": [{"id": "m1", "status": None}]}

        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                self.put(client, "nim", label="NVIDIA NIM",
                         base_url="https://integrate.api.nvidia.com/v1",
                         api_key="nvapi-stored-secret")
                with patch("backend.llm.provider_json", fake):
                    response = client.post("/api/llm/models", json={"provider_id": "nim"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["models"], [{"id": "m1", "status": None}])
                self.assertEqual(captured["key"], "nvapi-stored-secret")
                self.assertEqual(captured["base"], "https://integrate.api.nvidia.com/v1")

    def test_models_endpoint_unknown_provider_id_is_not_found(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                response = client.post("/api/llm/models", json={"provider_id": "ghost"})
                self.assertEqual(response.status_code, 404)

    def test_models_endpoint_still_accepts_a_direct_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(self.app(directory)) as client:
                response = client.post("/api/llm/models", json={
                    "base_url": "http://127.0.0.1:8081/v1", "api_key": ""})
                self.assertNotEqual(response.status_code, 422)
                self.assertNotEqual(response.status_code, 404)
