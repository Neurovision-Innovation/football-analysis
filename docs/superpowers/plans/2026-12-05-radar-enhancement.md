# Radar & System Enhancement Plan

## Goal: Make the top-down radar 100% fully wired, fluid, and integrated, plus enhance the overall system.

## Issues Identified

### Radar Fluidity & Integration
1. **No player movement trails** - Players disappear/reappear instead of showing smooth motion
2. **No speed visualization** - No color coding or sizing based on player speed
3. **No formation connection lines** - Players of same role aren't connected to show shape
4. **No ball trail/possession tracking** - Ball position history not shown
5. **No radar zoom/pan/reset** - Static view only
6. **Event markers are transient** - Only show during exact time window, no persistence
7. **No tactical zone overlay** - Defensive/midfield/attacking thirds not visually distinct beyond basic thirds

### Backend Gaps
1. **No real-time analysis mode** - Only batch file/pipe analysis
2. **FFmpeg error handling** - Weak in `prepare_hls`
3. **No analysis progress streaming** for pipe mode

### Frontend Gaps
1. **No keyboard shortcuts** for radar controls
2. **No radar snapshot/export** feature
3. **Layer toggles exist but limited functionality** - Some toggles don't change radar behavior meaningfully

## Plan

### Task 1: Radar player trails & motion smoothing
**Files:** `src/draw.js`
- Add trail history for each player (last N positions)
- Draw fade trails behind players
- Smooth interpolation already exists in `frameAt`, enhance rendering

### Task 2: Speed-based visualization on radar
**Files:** `src/draw.js`
- Color-code player dots by speed (green=slow, yellow=medium, red=fast)
- Size dots by speed
- Add speed ring around ball

### Task 3: Formation connection lines
**Files:** `src/draw.js`
- Connect players of same formation role with lines
- Show tactical shape (defensive line, midfield line, attack line)

### Task 4: Ball trail & possession zones
**Files:** `src/draw.js`
- Draw ball position history (last 5-10 positions)
- Highlight possession areas (where team has been most)

### Task 5: Radar controls (zoom, pan, reset)
**Files:** `src/main.jsx`, `src/draw.js`
- Add zoom in/out buttons
- Add pan support (drag to pan)
- Add reset view button
- Add keyboard shortcuts (arrows to pan, +/- to zoom, 0 to reset)

### Task 6: Event marker persistence on radar
**Files:** `src/draw.js`, `src/main.jsx`
- Show recent events (last 30s) as persistent markers
- Event timeline markers on the scrub bar

### Task 7: Backend real-time pipe mode & error handling
**Files:** `backend/analysis.py`, `backend/server.py`
- Improve FFmpeg error handling in `prepare_hls`
- Add analysis progress for pipe mode

### Task 8: Testing
**Files:** `tests/test_radar.py`, `tests/timeline.test.js`
- Add backend tests for radar data population
- Add frontend tests for radar layer toggles

## Global Constraints
- Never commit credentials, weights, or footage
- All detection is heuristic with explicit confidence
- Timeline JSON remains the canonical output
- Radar must render at 60fps
