# Neurovision Football Studio

A local React player and Python analysis worker for football footage. The recording stays separate from the JSON timeline. Changing a cue or shirt number never writes to the video. The included North FC–South FC demo uses generated video, tracks, and tactics. Club footage and match data are loaded separately by the operator.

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

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Bind only to loopback. This is a local single-user app with neither remote access nor multi-tenant authentication. Jobs and uploaded originals are saved in `data/`; `FOOTBALL_DATA` overrides that location. A process restart interrupts an active analysis job. Sources remain available in the job directory for a fresh run. The default local upload cap is 20 GiB. Analysis uploads a copy. Review-only playback uses a local browser object URL.

## Review and edit

1. **New video** opens a new recording and starts an empty timeline. For existing annotations, choose **Import JSON**, then **Attach source**. You can also import JSON after opening a new recording. Use the source offset control for a trimmed matching file. Annotations in image coordinates depend on the same framing as the analyzed recording.
2. Select a sequence or a timed annotation. Overlays are evaluated at the browser's presented video time. Timeline intervals are source milliseconds and end-exclusive. The player also reads the earlier `neurovision.football-overlay` JSON as a demo-compatible import.
3. Select **Add annotation**, choose a type and time range, and draw a line, polygon, ball point or tag. **Draw on video** records source pixels. **Draw on pitch** records field coordinates. Where a frame has supported calibration, the player projects geometry into the opposite pane. Otherwise draw once per required pane. Use the same ordered vertices for successive formation or zone keyframes to animate their shape. The player supports actor-bound endpoints loaded from JSON.
4. Save the cue, choose **Export JSON**, and keep it beside its source MP4. Export before reload or generating a replacement timeline. This build holds on-screen edits in memory until export.
5. The **Player report** shows track coverage, measured distance and observed peak speed when available, and a sampled position heatmap. Correct a known shirt number here. Print from this view to save a PDF.

## Analyze a new recording

Open a local recording and choose **Analyze**. With the default HOG worker, the app generates low-cost people candidates. It may miss distant players or mistake other people for players. For YOLO, install a compatible Ultralytics/PyTorch setup in the same environment and set `FOOTBALL_YOLO_MODEL` to an authorized local model file before starting the server. Accepted class labels include `person`, `player`, `goalkeeper`, `referee`, `ball` and `sports ball`. Check the model, weights and data permissions separately. For browser playback, use a browser-supported MP4 or WebM. PyAV may decode formats that the browser cannot play. Keep clean proxies and their alignment explicit.

Set team names, kit colors and the pitch size per match. Team color classification is an opt-in heuristic. For a fixed wide shot with all four corners visible, pause at the start of the intended interval and use **Mark fixed-camera corners**. Mark the corners in displayed order around the pitch. Specify the valid interval, then generate the timeline. Check the resulting world positions before using estimates in coaching. Without valid calibration the app keeps image tracks and suppresses metric speed and radar coordinates. Ball detector output is image-space only. To place an observed ball on the radar, add a ball cue on the pitch with its own time window or enter a reviewed `frames[].ball.pitch` in JSON. The app does not project an airborne image observation onto the pitch automatically.

CLI equivalent:

```bash
python -m backend.analysis /path/to/recording.mp4 -o match.timeline.json
```

Optional `--options settings.json` accepts `title`, `offset` (ms), `sampleHz`, `pitch` (metres), teams `a` and `b`, and `calibration` with `mode: "fixed"`, a matching convex image quadrilateral and source-time `start` / `end` (ms). Optional calibration field `pitch` supplies corresponding world anchors. Without it, the four world anchors are the corners in order.

## Current implementation boundary

The synchronized player, manual tactical editor, keyframe motion, JSON import/export, player reports and local CPU analysis workflow are implemented. The application does not yet deliver validated automatic calibration on moving Veo Follow Cam, automatic tactical judgment and event classification, reliable jersey re-identification, or automatically reconstructed 3D ball travel. The optional YOLO adapter requires separate weights and field validation. Multi-match accuracy, full-match scale and production deployment have not been verified. This is a runnable local build, with the supplied sample used only for regression.

## Build and checks

```bash
npm ci
npm test
npm run build
python -m compileall -q backend
```

See [Timeline format](TIMELINE.md) for the format consumed by the player. Build an offline review player with `python make_standalone.py Football_Studio_Player.html` after the frontend build. Regenerate the synthetic example with `python tools/make_demo.py` and FFmpeg on PATH. Use the application server for automatic detection.
