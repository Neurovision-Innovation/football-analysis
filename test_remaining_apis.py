"""Test remaining API workflows: HLS, LLM, Basic auth."""
import json
import urllib.request
import urllib.error
import base64

BASE = "http://127.0.0.1:8010"

def api(method, path, body=None, auth=None, timeout=30):
    url = BASE + path
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    if auth:
        token = base64.b64encode(f"{auth[0]}:{auth[1]}".encode()).decode()
        headers["Authorization"] = f"Basic {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body_data = resp.read()
            return resp.status, json.loads(body_data.decode()) if body_data else {}
    except urllib.error.HTTPError as e:
        body_data = e.read().decode()
        try:
            return e.code, json.loads(body_data)
        except:
            return e.code, {"detail": body_data}
    except Exception as e:
        return None, {"error": str(e)}

print("=" * 70)
print("WORKFLOW 5: HLS streaming endpoint")
print("=" * 70)

# First submit a job to get a source file
print("\n1. Submitting local analysis job for HLS test...")
payload = {
    "path": "veo/community-20240720.mp4",
    "options": {
        "title": "HLS test",
        "sampleHz": 2,
        "start": 0,
        "end": 30,
        "pitch": [105, 68],
        "teams": [
            {"id": "a", "name": "Team A", "color": "#060709", "classify": True},
            {"id": "b", "name": "Team B", "color": "#f9d45f", "classify": True}
        ]
    }
}
status, result = api("POST", "/api/jobs/local", payload)
print(f"   Submit: {status} -> {result}")
job_id = result.get("id")

if job_id:
    import time
    for i in range(60):
        time.sleep(5)
        status, job = api("GET", f"/api/jobs/{job_id}")
        state = job.get("state", "unknown")
        if state in ("done", "error", "cancelled"):
            print(f"   Job {state} after {(i+1)*5}s")
            break
    
    if state == "done":
        # Test HLS playlist generation
        print("\n2. Testing HLS playlist endpoint...")
        status, hls = api("GET", f"/api/jobs/{job_id}/hls/index.m3u8", auth=None)
        print(f"   HLS playlist: {status} (content type would be application/vnd.apple.mpegurl)")
        
        # Test HLS segment
        print("\n3. Testing HLS segment endpoint...")
        status, seg = api("GET", f"/api/jobs/{job_id}/hls/segment-00000.ts")
        print(f"   HLS segment: {status} (004 = not found if no segments yet)")

print("\n" + "=" * 70)
print("WORKFLOW 10: LLM coach integration")
print("=" * 70)

print("\n1. Testing LLM models endpoint...")
status, models = api("POST", "/api/llm/models", {
    "base_url": "http://localhost:11434/v1",
    "api_key": ""
})
print(f"   Models: {status} -> {models}")

print("\n2. Testing LLM report endpoint...")
status, report = api("POST", "/api/llm/report", {
    "provider": {"base_url": "http://localhost:11434/v1", "api_key": ""},
    "model": "llama3.2",
    "prompt": "Test prompt",
    "description": "Test description",
    "evidence": [{"id": "test1", "detail": "Test evidence", "start_ms": 0}],
    "frames": [],
    "tactical": False
})
print(f"   Report: {status} -> {report}")

print("\n" + "=" * 70)
print("WORKFLOW 12: Basic auth")
print("=" * 70)

print("\n1. Testing health endpoint (should be public)...")
status, health = api("GET", "/api/health")
print(f"   Health (no auth): {status} -> detector={health.get('detector')}")

print("\n2. Testing jobs endpoint without auth (should require auth if configured)...")
# No auth configured by default, so this should work
status, jobs = api("GET", "/api/jobs")
print(f"   Jobs (no auth): {status} -> {len(jobs.get('jobs', []))} jobs")

print("\n3. Testing jobs endpoint with wrong auth...")
status, jobs_auth = api("GET", "/api/jobs", auth=("wrong", "wrong"))
print(f"   Jobs (wrong auth): {status}")

print("\nAll API workflow tests complete.")
