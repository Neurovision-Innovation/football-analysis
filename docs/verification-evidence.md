# Verification evidence — 2026-12-04

This record describes what was actually executed on the Windows host for commit
`a04103b` and distinguishes verified behavior from known gaps. It is not a claim
that every feature in the product brief is complete.

## Environment

- Windows, repository at `D:\Docs\Personal\neurovision\project\football\football-analysis`.
- Python 3.12 virtual environment; Node.js test/build runner.
- NVIDIA Quadro RTX 3000, 6 GB.
- `torch 2.11.0+cu128`, CUDA 12.8, `torch.cuda.is_available() == True`.
- FFmpeg 9.0.1 on `PATH`; PyAV 17.1.0.
- Local llama.cpp OpenAI-compatible endpoint at `http://127.0.0.1:8081/v1`.
- Deployed local instance: `http://127.0.0.1:8010` (the Windows shortcut uses port 8010).

## Automated gates

Command:

```powershell
.\.venv\Scripts\python.exe tools\run_checks.py
```

Result from `reports/checks.json`:

| Gate | Result |
| --- | --- |
| python-compile | passed |
| python-tests | passed, 83 tests |
| node-tests | passed, 21 tests |
| frontend-build | passed |
| cli-analysis | passed |
| release-manifest | passed |

The branch CI run passed on both `windows-latest` and `ubuntu-latest`:
<https://github.com/Neurovision-Innovation/football-analysis/actions/runs/47247824995>

## Real browser workflow

Headless Chrome was driven through `playwright-core` against the deployed app.
The synthetic regression fixture was loaded through the real file input, uploaded
through `/api/uploads`, analyzed by the server, and opened in Review.

Observed:

- Upload completion returned a queued job; the job reached `done` with
  `"Timeline ready"`.
- The timeline contained 50 analyzed frames and 46 ball observations.
- Coverage text: `YOLO actor and image-ball candidates. No validated pitch
  calibration. World positions and speeds are unavailable.`
- Layer toggles (`Players`, `Speeds`, `Tactics`, `Ball`, `Camera area`) changed
  checked state and re-rendered the canvases.
- A timed annotation was saved, the notice changed to `Saved to the current
  timeline. Export JSON to retain it.`, and **Export JSON** produced a timeline
  file.
- The browser reported no page errors, no failed requests and no HTTP 4xx/5xx
  responses after the favicon fix.

The same flow was repeated with the YOLO detector and CUDA; the job took about
77 seconds for the 10-second synthetic clip, with 50 frames and 46 ball
detections. This is evidence that the GPU path runs, not evidence of full-match
throughput.

## Timestamped sidecars

After saving a cue at source time 1.000–3.000 s, **Export WebVTT** produced:

```text
WEBVTT

cue-cue-...
00:00:01.000 --> 00:00:03.000
Timestamped cue
kind=lane; id=cue-...
Exported as a timed sidecar.
```

**Export SRT** produced the same cue with `00:00:01,000 --> 00:00:03,000`.
The sidecars include label, kind, id and coaching note; they do not burn pixels
into the source video.

## HLS segmentation

After analysis, **HLS playback** requested
`/api/jobs/<id>/hls/index.m3u8`. The server generated a VOD playlist with FFmpeg
copy and served it with HTTP 206, followed by an MPEG-TS segment with HTTP 206:

```text
#EXTM3U
#EXT-X-VERSION:6
#EXT-X-TARGETDURATION:10
#EXT-X-MEDIA-SEQUENCE:0
#EXT-X-PLAYLIST-TYPE:VOD
#EXT-X-INDEPENDENT-SEGMENTS
#EXTINF:10.000000,
segment-00000.ts
#EXT-X-ENDLIST
```

The video element reached `readyState 4`, duration 10 s, currentTime advanced to
1.0224 s after play, and there were no page errors. The original recording was
not re-encoded and no second full-length video was produced.

## llama.cpp integration

`GET http://127.0.0.1:8081/v1/models` returned `football-vision-2b`. In the
**LLM coach** tab, **Load models** returned one model and **Run prompt** returned
a real response:

```json
{"summary":"I can read this request and will analyze it based on the provided information.","findings":[],"limitations":["Source description and evidence are empty, so no match-specific findings can be made.","No measured or annotated match evidence was supplied."]}
```

This verifies the local OpenAI-compatible transport; it does not verify football
reasoning quality.

## AirLLM provider (investigated, not model-tested)

AirLLM (lyogavin/airllm, v4.0.1) was investigated for running large LLMs on the
6 GB Quadro RTX 3000 Windows server. AirLLM streams one model layer at a time
from SSD to GPU, keeping no weights resident between tokens. A `backend/airllm_provider.py`
module was implemented and wired behind `FOOTBALL_LLM_PROVIDER=airllm`. It is
gated behind the setting, lazily imports `airllm`, fails loudly without CUDA or
without the package, and is tested with mocks (no model is downloaded).

Verified:
- `pip install airllm` is the installation step; `airllm` requires PyTorch with CUDA.
- The provider module raises `ProviderError` with a clear message when `airllm`
  is not installed, when CUDA is unavailable, or when `FOOTBALL_AIRLLM_MODEL`
  is not set.
- `list_models()` and `generate()` are exercised through mocked `AirLLMProvider`.
- `Settings` validates `FOOTBALL_LLM_PROVIDER`, `FOOTBALL_AIRLLM_COMPRESSION`
  (`4bit`/`8bit`/unset) and `FOOTBALL_AIRLLM_SHARD_PATH` (existing directory).
- `/api/health` reports `"llm_provider"` and `"airllm_model"`.

Not verified:
- No model was downloaded through AirLLM; end-to-end generation latency was not
  measured. Based on published reports, expect seconds per token on NVMe SSD
  (disk-bound), making AirLLM suitable for offline coaching reports, not interactive
  chat.
- `airllm` was not installed in this environment (avoiding a large dependency
  pull); the import path is tested by mocking.

Correlation with llama.cpp: both run models beyond native VRAM limits. llama.cpp
keeps quantized weights in system RAM and offloads selected layers to GPU
(~3–10x faster, RAM-resident). AirLLM keeps all weights on SSD and streams one
layer at a time to GPU (slower, but limited by SSD and layer size, not total
model size). llama.cpp at `http://127.0.0.1:8081/v1` remains the recommended
provider for interactive use on this 6 GB server; AirLLM is an escape hatch for
models that cannot run any other way locally.

## Veo source workflow

A public Veo match URL was accepted by the GUI, **Generate timeline** issued
`POST /api/jobs/veo`, and the server resolved the signed CDN source. The job
reported `Downloading Veo 0%` and a real progress value, then **cancel** moved it
to `cancelled`; the job directory contained only `job.json` and no partial
download.

The full 3.8 GB recording was not downloaded in this verification window. The
observed CDN rate was too slow for an end-to-end match run, so full-match Veo
download, analysis and review remain unverified.

## Authentication

Optional HTTP Basic authentication is implemented through
`FOOTBALL_AUTH_USER` and `FOOTBALL_AUTH_PASSWORD` (minimum eight characters).
Tests verify:

- `/api/health` remains public.
- `/api/jobs` returns 401 without credentials.
- Valid credentials return 200.
- Invalid credentials return 401.
- Half-configured credentials fail at settings construction.

The deployed local instance currently has authentication disabled and binds only
to `127.0.0.1`. Basic auth over plain HTTP is not suitable for public exposure;
use HTTPS and enable the credentials before LAN or remote access.

## GPU detector

CUDA was verified directly:

```text
torch 2.11.0+cu128 cuda 12.8 available True
Quadro RTX 3000
```

YOLO11n inference on a synthetic frame produced a `sports ball` detection on the
GPU. The GUI analysis health label is `YOLO yolo11n.pt cuda:0`. Model weights are
stored under ignored `data/models/` and are not committed.

## Known gaps

- Automatic pitch calibration from moving footage is not implemented; manual
  four-corner fixed-camera calibration remains required.
- Radar positions and speeds are only meaningful after valid calibration.
- Referee/goal/area classification and reliable jersey re-identification are not
  validated.
- Per-frame YOLO inference is slow; batching and full-match throughput were not
  benchmarked.
- Full Veo download/analysis, private Veo login flows, multi-tenant accounts and
  TLS termination were not verified.
- A stale process still owns port 8000 on this host. It is an older build and
  cannot be stopped from the current non-elevated session; use the 8010 shortcut
  or stop it from an elevated shell.

## 2026-12-07 — recording-crash and job-404 fixes

Two runtime failures were reproduced, traced to source, fixed, and both are
covered by regression tests.

### Reported failures

- Choosing a recording black-screened the review workspace with
  `Uncaught ReferenceError: d is not defined` from the minified bundle
  (`index-DeDCDAnO.js:52`).
- Generating a timeline failed when status polling received
  `GET /api/jobs/356f04d8100c41388bd24ab92696513f -> 404` while the same job
  record existed on disk.

### Root causes

1. `src/draw.js` painted goal boxes with `d` and `h`, identifiers declared only
   inside the preceding `if (layers.lines !== false)` block. Radar painting with
   the default `layers.goals` therefore threw. The same `paint()` path also
   called `renderFormations`, `renderEvents` and `renderTactics`, whose
   definitions were missing from `HEAD`, so fixing only `d`/`h` would have
   surfaced a second `ReferenceError`.
2. `FileJobRepository.save()` wrote every process through one shared
   `job.tmp`, and `load()` was not synchronized with the atomic replace. On
   Windows a concurrent status poll could observe `FileNotFoundError` or
   `PermissionError` (WinError 5) mid-replace. `job_or_404` mapped the resulting
   `ValueError` to 404, so a transient read race looked like a deleted job.

### Changes

- `src/draw.js`: goal boxes use local `depth`/`half`; restored formation and
  tactic renderers; event rendering uses normalized intervals, pitch points, or
  image-to-radar fallbacks; removed the duplicate missing event renderer.
- `src/timeline.js`: normalizes analyzer `start_ms`/`end_ms` records to v2
  `start`/`end` and gives zero-length observances a short visible span.
- `src/main.jsx`: passes the live radar zoom/pan refs into `paint()`, so the
  controls actually redraw the transform.
- `backend/jobs.py`: per-repository re-entrant lock around save/load/list/delete,
  unique temporary records, bounded replace/read retries, and an
  `UnreadableJobRecord` error distinct from a missing job.
- `backend/server.py`: `/api/jobs` reads through the locked service; corrupt
  records return 503 instead of 404.
- `backend/analysis.py`: restored the HOG fallback in `Detector.detect()`
  (the default path without YOLO weights previously called `None.predict`).
- Regression tests: `tests/draw.test.js`, interval normalization plus paint
  coverage in `tests/timeline.test.js`, `tests/test_jobs.py` concurrent
  save/load/list, `tests/test_server.py` concurrent HTTP polling and corrupt
  record status, `tests/test_analysis.py` HOG fallback.

### Verification executed

- `tools/run_checks.py`: python-compile, python-tests (132), node-tests (29),
  frontend-build, cli-analysis and release-manifest all `ok`.
- Reproduction of the original store race before the fix: concurrent
  `save()`/`load()` produced 1,753 errors in 3 s. After the fix the live HTTP
  probe performed 30 status/list polls during continuous record replacement
  with zero errors.
- Playwright, current production build, `http://127.0.0.1:8011`:
  choosing `tests/fixtures/synthetic.mp4` opened the review workspace with
  notice “Recording opened…”, both canvases painted (1,588 and 222,762 opaque
  pixels), and zero page/console errors.
- Restarted the deployed server on `http://127.0.0.1:8010`. It now serves
  `/assets/index-C651WBEC.js`; the old cached `/assets/index-DeDCDAnO.js`
  returns 404. `GET /api/jobs/356f04d8…` returns 200 (`state=interrupted`) and
  `/api/health` reports detector `HOG`.
- Live generation on the restarted server with the HOG path: submit local
  `synthetic-smoke-*.mp4` → `state=done`, `progress=1.0`; the returned timeline
  contained 50 frames and imported through the frontend `importTimeline`
  validator. The temporary job and source were deleted afterwards.

The browser must hard-refresh once to drop the old `index-DeDCDAnO.js` entry;
the server no longer serves that asset.

Known external gaps recorded above (real Veo footage, calibration/model quality,
GPU throughput, multi-tenant/TLS gates) remain unverified.

## 2026-12-08 — parallel coordinator, always-on annotations, player report, LLM model discovery

### Root cause of "nothing after hours of processing"

Every tactical detector (goals, passes, blocks, formations, empty spaces,
recoveries, transitions) is gated on pitch coordinates, and pitch coordinates
exist only when calibration succeeds. In the analyzed real match
(`data/jobs/7433…/timeline.json`, 134 MB, 70,508 frames, 1,445,477 player
observations) all pitch/projection fields were null because auto-calibration
failed on follow-cam footage — so every world-space detector correctly
returned zero and the backend emitted `cues: []`. The data was not lost; the
features were gated on evidence the run never had.

### Changes

- `backend/pipeline.py` (new): coordinator/worker parallel analysis for CPU
  (HOG) detectors — deterministic segment planning with warm-up overlap,
  process-pool dispatch, durable `chunk-<i>.json` checkpoints with resume,
  actor-identity reconciliation across chunk boundaries, shared compose.
  YOLO/CUDA stays single-worker (batching saturates the GPU). Small jobs
  (under `FOOTBALL_ANALYSIS_MIN_FRAMES`, default 1500 sampled frames) stay
  sequential because process spawn costs more than detection.
- `backend/analysis.py`: extracted `TrackerState` and `compose_timeline`
  (byte-identical golden output verified); new always-on annotation layer:
  per-actor and ball trace cues, camera-shot phase cues, image-space
  possession spans, image-space pass candidates built on touch events,
  `landmarks` (calibrated pitch spots projected back to image, or marked
  calibration suggestions), and a per-actor `players` report (samples,
  minutes, image/metric distance, top speed, confidence, heat grids).
  `sha256: "pipe"` placeholder removed — it failed the frontend digest
  contract; pipe sources now omit the digest.
- `backend/server.py`: gzip middleware (134 MB timelines shrink ~5x),
  `GET /api/jobs/{id}/players`.
- `src/draw.js`: `renderLandmarks` on both video and radar views.
- `src/main.jsx`: player roster table in the Player report tab (and fixed a
  `selectedRow` crash the browser check caught); Landmarks layer toggle.
- `src/Coach.jsx`: configured providers auto-load their model catalogue on
  selection (llama.cpp default `http://127.0.0.1:8081/v1`); player-report and
  landmark evidence rows appended to the LLM evidence.

### Verification

- `tools/run_checks.py`: all six gates ok (146 Python tests incl. new
  `tests/test_report.py`, 29 Node tests, build, CLI analysis, manifest).
- Golden compare: sequential analyzer output byte-identical after the
  refactor; parallel 3-worker run equals the golden timeline (positions,
  timestamps, ball, reconciled actor IDs — zero differences).
- Live API on port 8010: synthetic job → `done`; timeline served gzip-encoded
  (27,050 bytes on the wire); `landmarks=7`; `/players` endpoint 200.
- Playwright against the production build with a content-rich demo timeline:
  traces, possession, phase, landmark crosses and the pass correlation line
  render on BOTH the video canvas and the top-down radar (screenshots
  `reports/ui-final-review.png`, `reports/ui-final-radar-zoom.png`); player
  roster shows 3 actors with distance/speed/confidence; LLM coach auto-listed
  `football-vision-2b` from the local llama.cpp service; zero page errors
  after fixing the crash the check itself caught.

### Remaining limitations

- Auto-calibration on real follow-cam footage remains the blocker for metric
  outputs; manual four-corner calibration (Calibrate drawing tool) supplies it
  today. Uncalibrated traces/possession/passes are honest image-space
  estimates with reduced confidence.
- Real Veo footage, GPU latency and multi-tenant gates remain unverified.


## 2026-12-09/10 — LLM provider registry, auto-routing, evidence enrichment, football-tuned YOLO

### Implemented

- `backend/llm_registry.py`: persistent provider registry with DPAPI-encrypted
  API keys (`data/llm-providers.json`, user-scope `CryptProtectData`); keys
  never persist on non-Windows hosts (`needs_key` state, honest error).
- `backend/server.py`: `GET/PUT/DELETE /api/llm/providers`, and provider
  auto-routing in `POST /api/llm/report` — enabled providers tried by
  priority; HTTP 429/402 (and quota/rate-limit text) marks a 30-minute
  cooldown and falls through; every answer reports `served_by`; legacy
  direct-provider requests still work when nothing is configured.
- `src/Coach.jsx` + `src/llmProviders.js`: registry-driven provider list with
  state badges, save-to-registry with key storage, automatic-chain toggle,
  served-by attribution, and local model discovery probing 8081 then 8080
  (the deployed llama-server listens on 8080).
- `src/evidence.js`: `buildEvidence` now feeds timeline `events`,
  `formations` and `tactics` rows to the LLM (previously only cues, speeds,
  players and landmarks) with a hard 120-row cap and even sampling.
- `data/deploy/start-studio.ps1` + `stop-studio.ps1`: committed for the first
  time (`data/` was fully ignored though README documents them), preferring
  `yolo11x-football.pt` → `yolo11n-football-ball.pt` → `yolo11n.pt`, with
  image size 512 for the x-model to leave VRAM for the co-resident LLM.

### Verification executed

- `tools/run_checks.py`: all six gates ok (python-tests 164+registry/evidence
  additions, node-tests 37, build, cli-analysis, manifest).
- Registry: 11 unit tests including plaintext-never-on-disk, malformed-blob
  error, non-Windows degradation, corrupt-file quarantine.
- Routing: 7 HTTP tests — quota fall-through with state transitions, cooldown
  expiry, explicit `provider_id` bypass, all-fail 502 with last error, unknown
  id 404, key-material never in any response (audit redaction guard kept).
- Evidence: 4 node tests — 120-row cap on a 10k-cue/5k-event fixture, family
  coverage, event/formation/tactic row content, legacy-timeline tolerance.
- Football-tuned YOLO on this host: launcher `-Port 8012` health reports
  `YOLO yolo11x-football.pt cuda:0`; synthetic fixture job reached `done`
  with 8 tracked actors across 22 frames (HOG baseline: none); smoke job and
  source deleted afterwards.
