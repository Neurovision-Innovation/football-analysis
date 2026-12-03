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

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Bind only to loopback. This is a local single-user app with neither remote access nor multi-tenant authentication. Jobs, resumable upload sessions and uploaded originals are saved in `data/`; `FOOTBALL_DATA` overrides that location. On restart, queued work is resubmitted; a job that was running is marked interrupted and can be retried. The Source panel exposes cancel and retry controls, and terminal jobs can be deleted. Retention cleanup defaults to seven days. The default local upload cap is 20 GiB and large local files upload in resumable chunks. Analysis uploads a copy. Review-only playback uses a local browser object URL.

## Review and edit

1. In **Source**, choose a recording or paste a source URL. **New video** opens a local recording and starts an empty timeline. For existing annotations, choose **Import JSON**, then **Attach source**. You can also import JSON after opening a new recording. Use the source offset control for a trimmed matching file. Annotations in image coordinates depend on the same framing as the analyzed recording.
2. Select a sequence or a timed annotation. Overlays are evaluated at the browser's presented video time. Timeline intervals are source milliseconds and end-exclusive. The player also reads the earlier `neurovision.football-overlay` JSON as a demo-compatible import.
3. Select **Add annotation**, choose a type and time range, and draw a line, polygon, ball point or tag. **Draw on video** records source pixels. **Draw on pitch** records field coordinates. Where a frame has supported calibration, the player projects geometry into the opposite pane. Otherwise draw once per required pane. Use the same ordered vertices for successive formation or zone keyframes to animate their shape. The player supports actor-bound endpoints loaded from JSON.
4. Save the cue, choose **Export JSON**, and keep it beside its source MP4. Export before reload or generating a replacement timeline. This build holds on-screen edits in memory until export.
5. The **Player report** shows track coverage, measured distance and observed peak speed when available, and a sampled position heatmap. Correct a known shirt number here. Print from this view to save a PDF.

## Source URLs

- **Veo match page:** paste the match URL to associate it with the workspace, then open the match in Veo. Attach the authorized Follow Cam MP4 export for analysis and drawings.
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

Set team names, kit colors and the pitch size per match. Team color classification is an opt-in heuristic. For a fixed wide shot with all four corners visible, pause at the start of the intended interval and use **Mark fixed-camera corners**. Mark the corners in displayed order around the pitch. Specify the valid interval, then generate the timeline. Check the resulting world positions before using estimates in coaching. Without valid calibration the app keeps image tracks and suppresses metric speed and radar coordinates. Ball detector output is image-space only. To place an observed ball on the radar, add a ball cue on the pitch with its own time window or enter a reviewed `frames[].ball.pitch` in JSON. The app does not project an airborne image observation onto the pitch automatically.

CLI equivalent:

```bash
python -m backend.analysis /path/to/recording.mp4 -o match.timeline.json
```

Optional `--options settings.json` accepts `title`, `offset` (ms), `sampleHz`, `pitch` (metres), teams `a` and `b`, and `calibration` with `mode: "fixed"`, a matching convex image quadrilateral and source-time `start` / `end` (ms). Optional calibration field `pitch` supplies corresponding world anchors. Without it, the four world anchors are the corners in order.

## Current implementation boundary

The synchronized player, manual tactical editor, keyframe motion, JSON import/export, player reports and local CPU analysis workflow are implemented. Persistent jobs, resumable local uploads, cancellation/retry, retention cleanup, sampled source identity, request/storage limits, provider egress checks and an append-only audit log are implemented. The application does not yet deliver validated automatic calibration on moving Veo Follow Cam, automatic tactical judgment and event classification, reliable jersey re-identification, or automatically reconstructed 3D ball travel. The optional YOLO adapter requires separate weights and field validation. Multi-match accuracy, full-match scale, browser automation coverage and production deployment have not been verified. This is a runnable local build, with the supplied sample used only for regression.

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
