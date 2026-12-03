"""Egress, audit and body limits are enforced before expensive work starts."""
import asyncio
import ipaddress
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from backend.security import AuditLog, BodyLimitMiddleware, EgressError, EgressPolicy


class EgressPolicyTests(unittest.TestCase):
    def test_loopback_and_public_https_are_allowed(self):
        policy = EgressPolicy()
        self.assertEqual(policy.check("http://127.0.0.1:8081/v1"), "127.0.0.1")
        with patch("backend.security._addresses",
                   return_value=[ipaddress.ip_address("93.184.216.34")]):
            self.assertEqual(policy.check("https://integrate.api.nvidia.com/v1"),
                             "integrate.api.nvidia.com")

    def test_private_and_link_local_http_need_an_explicit_host(self):
        policy = EgressPolicy()
        for url in ("http://192.168.1.8:8081/v1", "http://10.0.0.8/v1",
                    "http://169.254.169.254/latest", "http://0.0.0.0:8000/v1"):
            with self.subTest(url=url):
                with self.assertRaises(EgressError):
                    policy.check(url)
        allowed = EgressPolicy({"192.168.1.8"})
        self.assertEqual(allowed.check("http://192.168.1.8:8081/v1"), "192.168.1.8")

    def test_private_https_without_allowlist_is_rejected(self):
        with self.assertRaises(EgressError):
            EgressPolicy().check("https://169.254.169.254/latest")

    def test_credentials_and_unknown_schemes_are_rejected(self):
        for url in ("http://user:pass@127.0.0.1/v1", "ftp://127.0.0.1/v1",
                    "http://127.0.0.1/v1?key=secret"):
            with self.subTest(url=url):
                with self.assertRaises(EgressError):
                    EgressPolicy().check(url)


class AuditLogTests(unittest.TestCase):
    def test_secrets_are_redacted_from_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.jsonl"
            log = AuditLog(path)
            log.record("provider", base_url="http://127.0.0.1/v1", api_key="super-secret",
                       headers={"Authorization": "Bearer super-secret"}, nested={"token": "abc"})
            text = path.read_text(encoding="utf-8")
            record = json.loads(text)
            self.assertEqual(record["event"], "provider")
            self.assertEqual(record["api_key"], "[redacted]")
            self.assertEqual(record["headers"]["Authorization"], "[redacted]")
            self.assertEqual(record["nested"]["token"], "[redacted]")
            self.assertNotIn("super-secret", text)

    def test_audit_never_fails_the_request(self):
        log = AuditLog(None)
        log.record("noop", value=1)


class BodyLimitMiddlewareTests(unittest.TestCase):
    @staticmethod
    def app():
        app = FastAPI()

        @app.post("/api/echo")
        async def echo(request: Request):
            return {"size": len(await request.body())}

        @app.post("/api/jobs")
        async def job(request: Request):
            return {"size": len(await request.body())}

        app.add_middleware(BodyLimitMiddleware, api_limit=10, upload_limit=100)
        return app

    def test_content_length_over_api_limit_is_rejected(self):
        client = TestClient(self.app())
        response = client.post("/api/echo", content=b"x" * 11)
        self.assertEqual(response.status_code, 413)
        self.assertIn("limit", response.json()["detail"])

    def test_upload_path_uses_upload_limit(self):
        client = TestClient(self.app())
        self.assertEqual(client.post("/api/jobs", content=b"x" * 50).status_code, 200)
        self.assertEqual(client.post("/api/jobs", content=b"x" * 101).status_code, 413)

    def test_streamed_oversize_without_content_length_is_rejected(self):
        client = TestClient(self.app())

        def chunks():
            yield b"x" * 8
            yield b"x" * 8

        response = client.post("/api/echo", content=chunks())
        self.assertEqual(response.status_code, 413)


if __name__ == "__main__":
    unittest.main()
