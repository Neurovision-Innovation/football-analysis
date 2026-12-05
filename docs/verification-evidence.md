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
