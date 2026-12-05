# Complete Remaining Football Analysis Features

> **For agentic workers:** Use `superpowers:executing-plans` for this plan. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Finish the remaining analysis, calibration, radar, actor, review, authentication/TLS, and deployment work with real-footage verification where input is available.

**Architecture:** Keep the existing single-process FastAPI worker. Add a batched detector path, a deterministic pitch-line calibration helper with an explicit confidence result, richer timeline observations (ball pitch position, roles, goals/areas), and frontend layer controls. Large local footage is attached to a job without copying it. TLS terminates at Uvicorn for LAN use.

**Tech Stack:** Python 3.12, FastAPI, PyAV, OpenCV, NumPy, Ultralytics YOLO, React 19, Canvas 2D, HLS.js, FFmpeg, Node test runner.

**Spec:** User request in this session; `docs/verification-evidence.md`; `docs/forensic-implementation-plan.md`.

## Global Constraints

- Never commit credentials, weights, or footage.
- CUDA must fail loudly when requested and unavailable.
- HLS uses stream copy; never re-encode or create a second full-length video.
- Real-footage claims require the actual file and an observable result.
- Synthetic fixtures must be labelled as synthetic.
- Every task has a failing test first, then implementation, then a passing test.

## Review Focus

- Empty or line-free frame during auto-calibration must return low confidence, not invented corners.
- YOLO batch out-of-memory must fail with a clear GPU error, not silently switch to CPU.
- A local import path outside the configured data directory must be rejected.
- A timeline with missing ball pitch data must still render image-only ball observations.
- TLS configuration with only one of certificate/key must fail at startup.

---

### Task 1: Batched GPU detection and observation enrichment

**Files:** `backend/analysis.py`, `tests/test_analysis.py`

**Interfaces:**
- Produces `Detector.detect_batch(frames: list[np.ndarray]) -> list[list[tuple[str, list[float], float]]]`.
- Produces `Detector.batch` from `FOOTBALL_YOLO_BATCH` (1..32, default 4).
- Adds `ball.pitch`, `ball.speed`, and actor `role` values `player|goalkeeper|referee|unknown`.

- [ ] Write failing tests for batch shape, role preservation, and ball pitch projection.
- [ ] Run tests and confirm failure.
- [ ] Implement batch detection and per-observation enrichment.
- [ ] Run tests and confirm pass.

### Task 2: Deterministic auto-calibration helper and API

**Files:** `backend/calibration.py`, `backend/server.py`, `tests/test_calibration.py`, `tests/test_server.py`

**Interfaces:**
- Produces `suggest_corners(image: np.ndarray, pitch: list[float]) -> dict` with `corners`, `confidence`, `method`, `warnings`.
- Produces `POST /api/calibration/suggest` accepting JSON `{image: data-url, pitch: [105,68]}`.
- Confidence is `0.0` when fewer than four plausible corners are found.

- [ ] Write failing synthetic-pitch and no-line tests.
- [ ] Run tests and confirm failure.
- [ ] Implement white-line mask, contour/quadrilateral scoring, and API route.
- [ ] Run tests and confirm pass.

### Task 3: Timeline layer semantics, marks, goals, and metadata

**Files:** `src/timeline.js`, `src/draw.js`, `tests/timeline.test.js`

**Interfaces:**
- Add kinds `mark`, `line`, `area`, `description`.
- Add layer keys `marks`, `tags`, `annotations`, `lines`, `areas`, `goals`, `metadata`, `referee`.
- Radar draws goal mouths and optional pitch areas; video draws metadata and description pills.
- Actors with `role === 'referee'` use a distinct ring and are hidden when `layers.referee` is false.

- [ ] Write failing timeline validation tests for the new kinds and layer-safe rendering data.
- [ ] Run tests and confirm failure.
- [ ] Implement timeline and draw changes.
- [ ] Run tests and confirm pass.

### Task 4: Auto-calibrate and layer controls in the UI

**Files:** `src/main.jsx`, `src/export.js`, `tests/export.test.js`

**Interfaces:**
- Captures the current video frame and posts it to `/api/calibration/suggest`.
- Shows suggested corners; accept applies them to the fixed calibration interval.
- Adds toggles for every layer from Task 3 and an “Add mark” action at the current time.
- Sidecar export includes `mark`, `line`, `area`, and `description` cues.

- [ ] Write failing export test for new kinds.
- [ ] Run tests and confirm failure.
- [ ] Implement UI, capture, toggles, mark action, and export.
- [ ] Run build and tests.

### Task 5: Local footage import for large files

**Files:** `backend/server.py`, `backend/config.py`, `tests/test_server.py`, `tests/test_config.py`

**Interfaces:**
- Produces `POST /api/jobs/local` with `{path, options}`.
- Accepts only existing files inside `settings.data_dir`; rejects traversal and missing files.
- Creates a normal job whose source path is the local file.

- [ ] Write failing allowed/rejected path tests.
- [ ] Run tests and confirm failure.
- [ ] Implement endpoint and validation.
- [ ] Run tests and confirm pass.

### Task 6: TLS/LAN deployment and auth documentation

**Files:** `backend/config.py`, `data/deploy/start-studio.ps1`, `README.md`, `tests/test_config.py`

**Interfaces:**
- `Settings.tls_cert`, `Settings.tls_key`; both or neither required.
- Start script accepts `-TlsCert` and `-TlsKey` and passes them to Uvicorn.
- Health remains public; all other routes require Basic auth when configured.

- [ ] Write failing TLS-pair validation tests.
- [ ] Run tests and confirm failure.
- [ ] Implement settings, launcher, and docs.
- [ ] Run tests and confirm pass.

### Task 7: Real-footage end-to-end and evidence

**Files:** `docs/verification-evidence.md`, `docs/forensic-implementation-plan.md`

**Interfaces:**
- Uses the downloaded public Veo match from `data/veo/community-20240720.mp4`.
- Runs a bounded section first, then full-match analysis if throughput permits.
- Verifies HLS review, layer toggles, annotation save, JSON/VTT/SRT export, and GPU identity in the browser.

- [ ] Import the local Veo file and run analysis with real GPU.
- [ ] Verify Review and HLS in a real browser.
- [ ] Record exact commands, durations, outputs, and remaining gaps.
- [ ] Run the full gate and commit/push/deploy.
