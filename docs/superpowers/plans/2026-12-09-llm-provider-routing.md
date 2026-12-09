# LLM Provider Registry, Auto-Routing and Evidence Enrichment — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The Coach uses configured LLM providers automatically (local llama.cpp, NVIDIA NIM, OpenRouter, any OpenAI-compatible endpoint) with user-supplied keys stored DPAPI-encrypted, falling through quota-exhausted providers, and always feeds the LLM the timeline's events/formations/tactics evidence.

**Architecture:** New `backend/llm_registry.py` persists provider entries (no key material in plaintext; DPAPI via ctypes crypt32 on Windows, keys never persisted on other OSes). Server gains registry CRUD endpoints and an auto-route wrapper around `write_report` that walks enabled providers by priority, marks quota/other failures with a cooldown, and reports `served_by`. Coach.jsx moves `buildEvidence` to `src/evidence.js` (adds events/formations/tactics rows) and reads the registry instead of hardcoded provider kinds. Deploy script prefers the football-tuned YOLO weights already on disk.

**Tech Stack:** Python 3.12 stdlib (urllib, ctypes/crypt32), FastAPI/pydantic, React 19, node:test.

**Spec:** chat thread 2026-12-09 (user requirements: any LLM source with user-provided keys; automatic use when configured and quota allows; tactical analysis coverage; football-tuned detection). Approved recommendation: DPAPI-encrypted keys; tier ladder local-3B → local-Tier2 → NIM/OpenRouter → custom; AirLLM stays an escape hatch (untouched).

## Global Constraints

- Keys are never returned by any GET endpoint, never logged, never written to timelines; audit records keep redacting credential-shaped fields (existing `security.AuditLog` behavior).
- `data/llm-providers.json` key blobs are DPAPI (`CryptProtectData`, user scope) base64; on non-Windows hosts `resolve()` raises `ProviderError("Enter the API key for this provider.")` and entries persist without keys.
- Auto-route falls through on: HTTP 429/402, provider text matching `insufficient_quota|quota|rate limit`; marks state `quota_exhausted` with a 30-minute cooldown that self-expires. Other `ProviderError`s mark `error` with the message and also fall through. A provider the user named explicitly (`provider_id`) is used alone.
- Evidence rows are capped: `buildEvidence` returns at most 120 rows total (API_LIMIT guard already in llm.py), events/formations/tactics rows each capped at 40, sampled evenly across the segment.
- Existing direct-provider request shape (`provider`+`model`+`prompt`) keeps working unchanged (backward compatibility with the current UI during rollout).
- The deployed Windows instance on port 8010 is the deployment target; server binds loopback only.

## Review Focus

- **Key leakage**: GET /api/llm/providers and PUT responses must never echo key material (plaintext or blob) — pinned by `test_provider_list_never_contains_key_material`.
- **Quota cooldown expiry**: a provider marked `quota_exhausted` becomes eligible again after 30 minutes without a restart — pinned by `test_quota_cooldown_expires`.
- **Explicit provider choice**: `provider_id` in the report request bypasses the chain and does not mutate other providers' state — pinned by `test_explicit_provider_skips_chain`.
- **Non-Windows registry**: registry CRUD works with `key_blob=None`; `resolve` raises the honest error — pinned by `test_non_windows_entries_persist_without_keys` (guarded to run on any OS with monkeypatched platform).
- **Huge timelines**: `buildEvidence` stays ≤120 rows on a timeline with 10,000 cues and 5,000 events — pinned by `test_evidence_row_cap`.

---

### Task 1: Provider registry with DPAPI key storage

**Files:**
- Create: `backend/llm_registry.py`
- Test: `tests/test_llm_registry.py`

**Interfaces:**
- Consumes: `Settings` (`backend/config.py`, has `data_dir`), `ProviderError` (`backend/llm.py`)
- Produces:
  - `ProviderEntry(BaseModel)`: `id: str (1..64)`, `label: str (1..80)`, `base_url: str`, `model: str = ""`, `enabled: bool = True`, `priority: int = 100`, `key_blob: str | None = None`, `state: str = "new"`, `last_error: str = ""`, `checked_at: float = 0.0`
  - `ProviderRegistry(settings)`: `.load() -> list[ProviderEntry]`, `.upsert(entry, api_key: str | None = None) -> ProviderEntry` (encrypts non-empty key via DPAPI), `.delete(id) -> bool`, `.resolve(entry) -> Provider` (decrypts; raises `ProviderError` when no key stored and provider requires one is unknown — resolution returns `Provider(base_url, api_key)` with whatever is stored), `.path` property
  - `dpapi_protect(data: bytes) -> bytes`, `dpapi_unprotect(data: bytes) -> bytes` — ctypes crypt32; `OSError("DPAPI is only available on Windows.")` elsewhere

- [ ] **Step 1: Write failing tests** — round-trip: `upsert(entry, api_key="sk-test-123")` then `load()` returns entry with `key_blob` set and no plaintext in the file bytes; `resolve()` returns a `Provider` whose secret equals `sk-test-123`; file on disk never contains `sk-test-123`; `delete` removes; non-Windows path: monkeypatch `llm_registry.sys.platform` to `"linux"`, `upsert(..., api_key="k")` stores `key_blob=None`, `resolve` raises `ProviderError` mentioning "Enter the API key"; malformed `key_blob` raises `ProviderError("Stored key is unreadable; enter it again.")`.
- [ ] **Step 2: Run** `.\.venv\Scripts\python.exe -m unittest tests.test_llm_registry -v` → FAIL (module missing).
- [ ] **Step 3: Implement** `backend/llm_registry.py` per signatures; store file atomically (reuse `backend/storage.py:atomic_json`); `load()` returns `[]` when the file is missing or unreadable (corrupt file renamed `.bad` with a logged note, never a crash).
- [ ] **Step 4: Run tests** → PASS.
- [ ] **Step 5: Commit** `feat: LLM provider registry with DPAPI key storage`.

### Task 2: Server endpoints + auto-route with quota fallback

**Files:**
- Modify: `backend/server.py` (LLM section, near lines 256–280)
- Modify: `backend/llm.py` (export a quota-classification helper)
- Test: `tests/test_server.py` (append to existing class patterns using the app factory fixture)

**Interfaces:**
- Consumes: `ProviderRegistry` (Task 1), `write_report(options)` existing signature
- Produces:
  - `GET /api/llm/providers` → `{"providers":[entry dicts without key_blob]}`
  - `PUT /api/llm/providers/{identifier}` body `{label, base_url, model?, enabled?, priority?, api_key?}` → 200 entry (no key material) | 422 validation
  - `DELETE /api/llm/providers/{identifier}` → `{"deleted": id}`
  - `ReportRequest` gains `provider_id: str = ""` (max 64)
  - `/api/llm/report` response gains `"served_by": {id, label}` when routed; on total failure 502 with the last `ProviderError` message
  - `llm.classify_provider_error(exc) -> "quota" | "auth" | "other"` (HTTP 429/402 or quota/rate-limit text → quota; 401/403 → auth; else other)

- [ ] **Step 1: Write failing tests** — (a) PUT then GET provider round-trip, response and subsequent GET contain no `key_blob` and no key substring; (b) auto-route: register two fake providers (first returns 429, second 200) via monkeypatched `provider_json`, POST report without `provider_id` → 200 with `served_by.id` = second, first entry state `quota_exhausted`; (c) cooldown: set `checked_at` in the past, provider retried; (d) explicit `provider_id` uses that provider only; (e) all providers failing → 502, message preserved; (f) unknown `provider_id` → 404.
- [ ] **Step 2: Run** `.\.venv\Scripts\python.exe -m unittest tests.test_server -v` → new tests FAIL.
- [ ] **Step 3: Implement** endpoints + routing loop in `server.py`; `classify_provider_error` in `llm.py`; route order: enabled by `(priority, id)`; skip entries whose state is `quota_exhausted` and `checked_at` within 1800 s; update entry `state`/`last_error`/`checked_at` and persist after each attempt.
- [ ] **Step 4: Run** full `tests.test_server` → PASS (existing tests unchanged).
- [ ] **Step 5: Commit** `feat: provider registry endpoints and auto-route with quota fallback`.

### Task 3: Coach UI — registry-driven providers, status, served_by

**Files:**
- Create: `src/llmProviders.js`
- Modify: `src/Coach.jsx` (provider list source, key input, status badges, served_by display; local default probe 8081 then 8080)
- Test: `tests/llmProviders.test.js`

**Interfaces:**
- Consumes: Task 2 endpoints
- Produces: `mergeProviders(registryEntries) -> [{kind, title, base, fromRegistry:bool}]` (registry entries first by priority, then the four manual kinds `local|nvidia|openrouter|custom` that are not registry-covered), `probeLocalBases() -> ["http://127.0.0.1:8081/v1","http://127.0.0.1:8080/v1"]`

- [ ] **Step 1: Write failing node tests** — merge puts registry entries first in priority order, dedupes manual `local` when a registry entry has the same base URL, keeps manual kinds otherwise; probe order constant.
- [ ] **Step 2: Run** `node --test tests/llmProviders.test.js` → FAIL.
- [ ] **Step 3: Implement** `src/llmProviders.js`; wire Coach.jsx: fetch providers on mount, save key/base/model via PUT, status badge from `state`, report meta `served_by` shown next to the answer, "Load models" falls back to 8080 when 8081 fails.
- [ ] **Step 4: Run** node tests → PASS; `npm run build` → PASS.
- [ ] **Step 5: Commit** `feat: Coach uses the provider registry with status and served_by`.

### Task 4: Evidence enrichment — events, formations, tactics

**Files:**
- Create: `src/evidence.js` (move `buildEvidence` out of `Coach.jsx`, extend it)
- Modify: `src/Coach.jsx` (import from `src/evidence.js`)
- Test: `tests/evidence.test.js`

**Interfaces:**
- Consumes: timeline v2 document (`segments[0].events|formations|tactics`, `cues`, `players`, `landmarks`, `coverage`)
- Produces: `buildEvidence(data, segment) -> [{id, start_ms, detail}]` — same shape as today, plus:
  - `event-N` rows from `data.segments[0].events` (fields: label/kind, start_ms, confidence when present), capped 40, evenly sampled
  - `formation-N` rows (team, backline/midfield/attack line counts, phase), capped 40
  - `tactic-N` rows (transition kind, from→to, start), capped 40
  - total cap 120 (cues sampled evenly as today, then players, landmarks, coverage preserved)

- [ ] **Step 1: Write failing node tests** — timeline fixture with 5000 events/100 formations/60 tactics/10000 cues → row count ≤120 and includes ≥1 event, ≥1 formation, ≥1 tactic row; empty segments → no crash; ids unique.
- [ ] **Step 2: Run** `node --test tests/evidence.test.js` → FAIL.
- [ ] **Step 3: Implement** `src/evidence.js`; update Coach.jsx import; keep the exported name/signature identical.
- [ ] **Step 4: Run** node tests + `npm run build` → PASS.
- [ ] **Step 5: Commit** `feat: feed timeline events, formations and tactics to the LLM coach`.

### Task 5: Deploy script — football-tuned YOLO preference

**Files:**
- Modify: `data/deploy/start-studio.ps1` (model selection block, lines ~47–58)

**Interfaces:**
- Consumes: existing env contract (`FOOTBALL_YOLO_MODEL`, `FOOTBALL_YOLO_DEVICE=auto`, `FOOTBALL_YOLO_IMGSZ`, `FOOTBALL_YOLO_CONF`)
- Produces: preference order `data\models\yolo11x-football.pt` → `data\models\yolo11n-football-ball.pt` → `data\models\yolo11n.pt`; when the x-model is selected and `FOOTBALL_YOLO_IMGSZ` unset, default `512` (VRAM headroom alongside the resident 3B LLM)

- [ ] **Step 1: Edit** the selection block to the preference order above; leave all user-set env overrides untouched.
- [ ] **Step 2: Verify** on this host: copy `C:\projectos\ai\football-analysis-system\models\yolo11x-football.pt` into `data\models\`, run the script with `-Port 8012`, `/api/health` reports the football model and device `cuda:0`; run one synthetic local job → `done`; stop that instance.
- [ ] **Step 3: Commit** `feat: prefer football-tuned YOLO weights in the Windows launcher`.

### Task 6: Gate, docs, push, deploy

- [ ] **Step 1:** `.\.venv\Scripts\python.exe tools\run_checks.py` → all six gates ok (node tests now include `llmProviders.test.js`, `evidence.test.js`; python tests include `test_llm_registry.py`).
- [ ] **Step 2:** Append a dated section to `docs/verification-evidence.md` describing what was executed (registry round-trip, quota fallback simulation, served_by, YOLO switch, health, live job).
- [ ] **Step 3:** Commit docs; `git push origin master` (verify branch name with `git branch --show-current` first).
- [ ] **Step 4:** Restart the deployed instance on port 8010 via `data\deploy\start-studio.ps1 -Port 8010`; verify `/api/health` (football YOLO model, `cuda:0`), submit one synthetic job → `done`, GET `/api/jobs/{id}/players` → 200; GET `/api/llm/providers` → `{"providers":[...]}`.
- [ ] **Step 5:** Regenerate `..\Football_Studio_Player.html` via `make_standalone.py`; final summary to the user.
