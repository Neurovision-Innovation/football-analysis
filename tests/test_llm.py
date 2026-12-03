"""Provider protocol tests using an isolated HTTP server."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
import unittest

from backend.llm import Provider, ProviderError, ReportRequest, list_models, write_report


@contextmanager
def local_provider(findings):
    requests = []

    class Service(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, doc):
            body = json.dumps(doc).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            requests.append((self.path,self.headers.get("Authorization"),None))
            self.respond({"data":[{"id":"test-instruct","status":{"value":"loaded"}}]})

        def do_POST(self):
            data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path,self.headers.get("Authorization"),data))
            self.respond({"choices":[{"message":{"content":json.dumps({
                "summary":"Report response", "findings":findings, "limitations":[],
            })}}]})

    with ThreadingHTTPServer(("127.0.0.1",0),Service) as server:
        thread=Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


class ProviderTests(unittest.TestCase):
    def test_inventory_and_report_use_real_provider_requests(self):
        findings=[{"text":"Reviewed passing option","evidence_ids":["coach-1"]}]
        with local_provider(findings) as (base, requests):
            provider=Provider(base_url=base,api_key="test-key")
            self.assertEqual(list_models(provider),[{"id":"test-instruct","status":"loaded"}])
            report=write_report(ReportRequest(provider=provider,model="test-instruct",
                prompt="Summarize",description="Test source description",evidence=[
                    {"id":"coach-1","detail":"Pass option","start_ms":1500}]))
            self.assertEqual(report["findings"][0]["evidence"][0]["start_ms"],1500)
            self.assertEqual(requests[0][:2],("/v1/models","Bearer test-key"))
            self.assertEqual(requests[1][0],"/v1/chat/completions")
            payload=json.loads(requests[1][2]["messages"][1]["content"])
            self.assertEqual(payload["source_description"],"Test source description")
            self.assertNotIn("test-key",str(payload))

    def test_rejects_invented_citation(self):
        with local_provider([{"text":"Unsupported","evidence_ids":["missing"]}]) as (base,_):
            with self.assertRaisesRegex(ProviderError,"not supplied"):
                write_report(ReportRequest(provider=Provider(base_url=base),model="test-instruct",prompt="Report"))

    def test_rejects_base_with_embedded_credentials(self):
        with self.assertRaises(ProviderError):
            list_models(Provider(base_url="http://user:pass@127.0.0.1:8080/v1"))


if __name__=="__main__":
    unittest.main()
