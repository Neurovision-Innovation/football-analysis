# Neurovision Football Studio

A local React player and Python analysis worker for football footage. The recording stays separate from the JSON timeline. Changing a cue or shirt number never writes to the video. The workspace starts without a recording. Generated footage and tracks are kept only as regression fixtures under `tests/fixtures`; the application does not serve them.

## Start the application

Clone the repository and open a terminal in its root. Use Node.js 22.12 or newer and Python 3.11 or 3.12. Build the frontend before starting the Python server.

```bash
npm ci
npm run build
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

On Windows PowerShell use these paths:

```powershell
npm ci
npm run build
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Bind only to loopback. The Windows start shortcut uses port `8010` to avoid an existing local service; the manual command above uses `8000`. Jobs, resumable upload sessions and uploaded originals are saved in `data/`; `FOOTBALL_DATA` overrides that location. On restart, queued work is resubmitted; a job that was running is marked interrupted and can be retried. The Source panel exposes cancel and retry controls, and terminal jobs can be deleted. Retention cleanup defaults to seven days. The default local upload cap is 20 GiB and large local files upload in resumable chunks. Analysis uploads a copy. Review-only playback uses a local browser object URL.

### Auto-start on Windows boot / logon

The Windows launcher (`data/deploy/start-studio.ps1`) is configured to start automatically on user logon via two mechanisms:

1. **Startup folder shortcut**: `Neurovision Football Studio.lnk` in `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\`, which launches `powershell.exe -ExecutionPolicy Bypass -File "data\deploy\start-studio.ps1" -Port 8010 -BindHost 127.0.0.1` on logon.
2. **Registry Run key**: `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\NeurovisionFootballStudio` with the same command.

These start the app on port `8010` bound to `127.0.0.1`. System-level boot (before user login) requires elevation; use an elevated PowerShell session to register a scheduled task with `schtasks /Create /SC ONSTART` if needed.

To disable auto-start, delete the shortcut and remove the registry value:

```powershell
Remove-Item "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup\Neurovision Football Studio.lnk" -Force
Remove-ItemProperty -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name "NeurovisionFootballStudio" -Force
```

### Authentication

The default local build has no login. To protect a shared or LAN instance, set both `FOOTBALL_AUTH_USER` and `FOOTBALL_AUTH_PASSWORD` (at least eight characters) before starting the server. The app then requires HTTP Basic authentication for the page and API; only `GET /api/health` remains public for local monitoring. Half-configured credentials fail at startup. Basic auth over plain HTTP is only suitable for a trusted loopback/LAN path: put the app behind HTTPS (a reverse proxy is fine) before exposing it beyond the local machine. This is single-user authentication, not multi-tenant accounts or role separation.

## Review and edit

1. In **Source**, choose a recording or paste a source URL. **New video** opens a local recording and starts an empty timeline. For existing annotations, choose **Import JSON**, then **Attach source**. You can also import JSON after opening a new recording. Use the source offset control for a trimmed matching file. Annotations in image coordinates depend on the same framing as the analyzed recording.
2. Select a sequence or a timed annotation. Overlays are evaluated at the browser's presented video time. Timeline intervals are source milliseconds and end-exclusive. The player also reads the earlier `neurovision.football-overlay` JSON as a demo-compatible import.
3. Select **Add annotation**, choose a type and time range, and draw a line, polygon, ball point or tag. **Draw on video** records source pixels. **Draw on pitch** records field coordinates. Where a frame has supported calibration, the player projects geometry into the opposite pane. Otherwise draw once per required pane. Use the same ordered vertices for successive formation or zone keyframes to animate their shape. The player supports actor-bound endpoints loaded from JSON.
4. Save the cue, choose **Export JSON**, and keep it beside its source MP4. Export before reload or generating a replacement timeline. This build holds on-screen edits in memory until export. **Export WebVTT** and **Export SRT** create timestamped text sidecars with the cue label, kind, id and coaching note; they do not burn pixels into the source video.
5. The **Player report** shows track coverage, measured distance and observed peak speed when available, and a sampled position heatmap. Correct a known shirt number here. Print from this view to save a PDF.

### Segmented HLS playback

After a server-side analysis, select **HLS playback** in Review. The server uses FFmpeg to copy the source streams into a VOD playlist and MPEG-TS segments under the job directory; it does not re-encode or create a second full-length video. The player uses the same source timestamps, so annotations and the radar stay synchronized. The first request generates the segments, which can take time for a long recording. HLS requires `ffmpeg` on `PATH` or `FOOTBALL_FFMPEG`; the health response reports `"hls": true|false`. If FFmpeg is unavailable the button returns an explicit error instead of a silent fallback.

## Source URLs

- **Veo match page:** paste an `https://app.veo.co/matches/...` URL. **Generate timeline** asks the local server to resolve the match, download the follow-cam MP4 from Veo's signed CDN URL, and run analysis. The match must be one your Veo account or share link can access. A private match that requires a browser session cannot be fetched server-side; use a public/share link, or attach the authorized Follow Cam export. The downloaded recording is retained under the job directory and is served back to the local player. The application does not bypass Veo access controls.
- **YouTube:** paste a video, Shorts, or youtu.be URL to preview it in the official embedded player, subject to the video's embedding settings. Attach a copy you are authorized to use for frame analysis. The workspace does not download the YouTube stream.
- **Direct video URL:** open an HTTP(S) link whose path ends in MP4, M4V, MOV, WebM or MKV for browser playback. **Generate timeline** reads a direct URL only when the host permits cross-origin downloads. Direct URL downloads are limited to 512 MB; for larger footage or a host that blocks downloads, attach a local copy. Browser codec support still applies.
- **Local file:** attach an authorized download or original recording. Local uploads are resumable and can exceed the direct-URL limit. Source descriptions and links can accompany exported timelines. Signed query strings from direct video URLs are omitted.

## LLM coach

Open **LLM coach**. Choose local llama.cpp/llama-swap, NVIDIA NIM, OpenRouter, or a custom OpenAI-compatible provider. Enter the API base URL up to `/v1` (or the provider's equivalent prefix), add a key if required, and choose **Load models** or enter a model ID manually. Write an analysis prompt and choose **Run prompt**. With no timeline evidence the response can plan an analysis. From a timeline, the request includes a summary of the selected sequence, evidence IDs, measurements where available and coach-authored annotations. Report evidence links seek to source time. An LLM does not decode a Veo watch page or create measurements.

The provider receives the prompt, source description and compact evidence summary, without attached footage. A key is used for the current browser session and forwarded by the local server to the selected provider. It is not stored in timelines or on disk, and audit records redact credential-shaped fields and bearer tokens. The server applies an egress policy: loopback HTTP, public HTTPS, and explicitly configured LAN hosts are allowed; private, link-local and metadata addresses are refused unless the host is listed. Keep the API bound to loopback and use HTTPS for cloud providers. Local HTTP may be used for a trusted LAN llama.cpp endpoint.

### Windows CUDA vision server

Run from the repository root in PowerShell. The launcher looks for a recent CUDA-enabled native llama.cpp server on PATH, in a running local llama.cpp process, or in its own application folder. Use `-LlamaServerPath` for an existing binary in another folder. With `-InstallLlamaCpp` it can install the official Windows x64 CUDA build and matching runtime in the application folder if needed.

```powershell
.\tools\Start-FootballVision.ps1 -InstallLlamaCpp -Model 2B -LongContext
```

The launcher verifies both Qwen weight files using pinned SHA-256 values. It listens locally at `http://127.0.0.1:8081/v1` and prints the active model ID and log locations. Pass `-ImagePath 'D:\path\frame.jpg'` for a real multimodal request. The **LLM coach** can use this endpoint for text reports or captured frames. Pause the recording, choose **Capture for LLM**, select the vision model, then run the prompt with frames. Up to three snapshots are sent only when you choose to run the prompt. If the browser restricts frame capture, attach an authorized local copy.

The default context is 4,096 tokens. `-LongContext` requests 32,768 and selects an 8-bit KV cache on the GPU. Use `-ContextSize 65536` to try a larger window, or `-CpuKvCache -CpuProjector` to use more RAM when VRAM is tight. Context size is a request and sustained inference depends on the available RAM, VRAM and image sizes. The launcher uses one concurrent slot. If a matching server already owns the port it reuses that server with its existing settings. Restart that server or select an unused port to change memory settings.

Reproduce the launcher checks with `python tools/test_vision_launcher.py` and PowerShell on PATH. The test service verifies the HTTP contract without running GPU inference.

### Provider endpoints

- NVIDIA NIM: `https://integrate.api.nvidia.com/v1`
- OpenRouter: `https://openrouter.ai/api/v1`
- llama.cpp/llama-swap: supply the address that is reachable from the Football Studio Python server.

## Analyze a new recording

Open a local recording and choose **Analyze**. With the default HOG worker, the app generates low-cost people candidates. It may miss distant players or mistake other people for players. For YOLO, install a compatible Ultralytics/PyTorch setup in the same environment and set `FOOTBALL_YOLO_MODEL` to an authorized local model file before starting the server. Accepted class labels include `person`, `player`, `goalkeeper`, `referee`, `ball` and `sports ball`. Check the model, weights and data permissions separately. For browser playback, use a browser-supported MP4 or WebM. PyAV may decode formats that the browser cannot play. Keep clean proxies and their alignment explicit.

Set team names, kit colors and the pitch size per match. Choosing a kit color enables the team-color heuristic automatically; it remains an opt-in, reviewable classification. For a fixed wide shot with all four corners visible, pause at the start of the intended interval and use **Mark fixed-camera corners**. Mark the corners in displayed order around the pitch. Specify the valid interval, then generate the timeline. Check the resulting world positions before using estimates in coaching. Without valid calibration the app keeps image tracks and suppresses metric speed and radar coordinates. Ball detector output is image-space only. To place an observed ball on the radar, add a ball cue on the pitch with its own time window or enter a reviewed `frames[].ball.pitch` in JSON. The app does not project an airborne image observation onto the pitch automatically.

### CUDA / YOLO analysis

The default worker is OpenCV HOG on the CPU. To use an NVIDIA GPU, install the optional runtime and point the server at an authorized local weight file:

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
$env:FOOTBALL_YOLO_MODEL = 'D:\models\yolo11s.pt'
$env:FOOTBALL_YOLO_DEVICE = 'cuda:0'   # or 'auto'
$env:FOOTBALL_YOLO_IMGSZ = '960'       # lower to 640 if VRAM is tight
.\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

The health endpoint reports the active model and device. `FOOTBALL_YOLO_DEVICE=cuda:0` fails loudly when analysis starts if CUDA is unavailable; it never silently falls back and claims GPU execution. On a 6 GB card, close other GPU applications or use a smaller model such as `yolo11n.pt`/`yolo11s.pt` and a lower `FOOTBALL_YOLO_IMGSZ`. The Windows start wrapper automatically uses `data/models/yolo11n.pt` when present and defaults the device to `auto`. Model weights are not committed to this repository. The per-frame YOLO path has been exercised on the synthetic fixture; full-match throughput, multi-match accuracy and tracking quality still require validation on the target footage. Frame-by-frame inference is not a substitute for a batched production pipeline.

CLI equivalent:

```bash
python -m backend.analysis /path/to/recording.mp4 -o match.timeline.json
```

Optional `--options settings.json` accepts `title`, `offset` (ms), `sampleHz`, `pitch` (metres), teams `a` and `b`, and `calibration` with `mode: "fixed"`, a matching convex image quadrilateral and source-time `start` / `end` (ms). Optional calibration field `pitch` supplies corresponding world anchors. Without it, the four world anchors are the corners in order.

### AirLLM local inference (large models on 6 GB VRAM)

`FOOTBALL_LLM_PROVIDER=airllm` enables AirLLM (https://github.com/lyogavin/airllm) as a local, layer-streamed LLM provider for the Coach reports. AirLLM keeps no model weights resident in VRAM between tokens: it streams one layer at a time from SSD/disk to the GPU, so a 6 GB card can load models far larger than its VRAM (for example a 70B model in ~4 GB of VRAM). The trade-off is latency: every token reads the full split model from disk, so expect seconds per token. AirLLM is suited to offline coaching reports and one-off analysis, not interactive chat.

Install it in the Football Studio environment:

```powershell
.\.venv\Scripts\python.exe -m pip install airllm
```

Then configure the model and start the server:

```powershell
$env:FOOTBALL_LLM_PROVIDER = "airllm"
$env:FOOTBALL_AIRLLM_MODEL = "Qwen/Qwen3-4B-Instruct"   # or any Hugging Face model ID
$env:FOOTBALL_AIRLLM_COMPRESSION = "4bit"              # optional: 4bit or 8bit block-wise compression
$env:FOOTBALL_AIRLLM_SHARD_PATH = "D:\data\airllm-shards"  # optional: fast NVMe directory for layer shards
$env:FOOTBALL_AIRLLM_PREFETCHING = "true"
.\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

AirLLM requires PyTorch with CUDA (already installed), ~16 GB of system RAM, and roughly twice the model's weight size in free SSD space (original checkpoint + layer shards). Use `FOOTBALL_AIRLLM_DELETE_ORIGINAL` is not supported; manage the Hugging Face cache manually. `GET /api/health` reports `"llm_provider": "airllm"` and `"airllm_model"` when AirLLM is active.

#### AirLLM vs llama.cpp

| | llama.cpp (default, port 8081) | AirLLM (optional) |
|---|---|---|
| Delivery | OpenAI-compatible HTTP server, separate process | Python library, in-process |
| VRAM strategy | Quantized GGUF weights in RAM, selected layers offloaded to GPU | All weights on SSD, one layer streamed to GPU at a time |
| Speed | RAM-resident weights; ~3–10x faster than AirLLM for interactive use | Disk-bound; seconds per token |
| Model size that fits | Limited by RAM + GPU offload | Limited by SSD; layer size, not total size |
| Best for | Interactive coaching, chat, iteration | Offline reports, models too large for any other local path |

Both approaches keep weights out of native VRAM when they don't fit; llama.cpp offloads to system RAM, AirLLM offloads to disk. On this 6 GB Quadro RTX 3000 server, llama.cpp remains the recommended provider for interactive use. AirLLM is an escape hatch for models that cannot run any other way locally.

## Current implementation boundary

The synchronized player, manual tactical editor, keyframe motion, JSON import/export, WebVTT/SRT sidecar export, on-demand segmented HLS playback, player reports, optional Basic authentication, local CPU analysis workflow, CUDA/YOLO adapter and server-side Veo follow-cam download workflow are implemented. Persistent jobs, resumable local uploads, cancellation/retry, retention cleanup, sampled source identity, request/storage limits, provider egress checks and an append-only audit log are implemented. The application does not yet deliver validated automatic calibration on moving Veo Follow Cam, automatic tactical judgment and event classification, reliable jersey re-identification, or automatically reconstructed 3D ball travel. The optional YOLO adapter requires separate weights and field validation. Private Veo matches that require a browser login are not fetched; use a public/share link or an authorized export. Multi-match accuracy, full-match scale, GPU throughput, browser automation coverage and multi-tenant deployment have not been verified. This is a runnable local build, with the supplied sample used only for regression.

## Build and checks

```bash
npm ci
npm test
npm run build
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -p "test_*.py"
python tools/run_checks.py
```

`tools/run_checks.py` runs the Python and Node suites, the production build, a CLI analysis of the synthetic fixture and manifest generation, then writes `reports/checks.json`. `tools/build_manifest.py` records source, media and timeline digests, configured limits, model licences and footage permissions. Missing permissions or licences are explicit limitations, never implied approval; only pass `--metadata` for records you can substantiate. The workflow in `.github/workflows/ci.yml` runs the same gate on Ubuntu and Windows and uploads the reports.

See [Timeline format](TIMELINE.md) for the format consumed by the player. Build an offline review player with `python make_standalone.py Football_Studio_Player.html` after the frontend build. Regenerate the synthetic example with `python tools/make_demo.py` and FFmpeg on PATH. Use the application server for automatic detection.

See the [forensic audit and implementation plan](docs/forensic-implementation-plan.md) for missing integrations, acceptance gates, and the coding-agent brief.
