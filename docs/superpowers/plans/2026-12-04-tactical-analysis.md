# Tactical Analysis Implementation Plan

**Goal:** Add event detection, formation/block analysis, tactical pattern recognition, and LLM-based insights to produce a complete match analysis JSON for the player/radar system.

**Architecture:**
- `backend/events.py` - Detect football events (goal, corner, penalty, free kick, kick off, offside, hand ball, ball out, fault)
- `backend/formation.py` - Classify players into formation roles, detect blocks (defense/attack/midfield), track transitions
- `backend/analysis.py` - Integrate events + formations into timeline output
- `src/timeline.js` - Validate events/formations/tactics schema
- `src/draw.js` - Render events, formations, tactical markings on radar
- `src/main.jsx` - UI for events, formations, tactical insights
- AirLLM/llama.cpp - LLM tactical pattern analysis

**Tech Stack:** Python 3.12, OpenCV, NumPy, React 19, Canvas 2D, AirLLM/llama.cpp

**Spec:** User request for full-game tactical analysis with events, formations, transitions, and LLM insights.

## Global Constraints

- Never commit credentials, weights, or footage.
- All detection is heuristic-based with explicit confidence; LLM provides interpretation, not ground truth.
- Timeline JSON remains the canonical output; radar transposes 3D pitch to 2D top view.
- Events must be timestamped and linked to actors and pitch positions.

## Review Focus

- Empty pitch or missing calibration must produce empty events, not invented ones.
- Ball outside pitch bounds must be flagged as ball_out, not a pitch position.
- Offside detection requires at least two defenders and the ball; otherwise skip.
- Formation classification must handle missing players gracefully.
- LLM analysis must cite evidence IDs, never fabricate events.

---

### Task 1: Event detection module

**Files:**
- Create: `backend/events.py`
- Test: `tests/test_events.py`

**Interfaces:**
- `detect_events(frames, pitch, calibration, teams) -> list[dict]`
- Event kinds: goal, corner_kick, penalty, free_kick, kick_off, offside, hand_ball, ball_out, fault
- Each event: {id, kind, label, start_ms, end_ms, actors, pitch, image, note, confidence}

- [ ] Write failing tests for ball_out, goal, kick_off detection
- [ ] Run test to verify it fails
- [ ] Implement event detection heuristics
- [ ] Run test to verify it passes
- [ ] Commit

### Task 2: Formation and block analysis module

**Files:**
- Create: `backend/formation.py`
- Test: `tests/test_formation.py`

**Interfaces:**
- `classify_formation_roles(players, pitch, teams) -> dict[actor_id, role]`
- `detect_blocks(frames, pitch) -> list[dict]` (defense_block, attacking_block, midfield_block, transition)
- `detect_transitions(blocks) -> list[dict]`

- [ ] Write failing tests for role classification and block detection
- [ ] Run test to verify it fails
- [ ] Implement formation classification and block detection
- [ ] Run test to verify it passes
- [ ] Commit

### Task 3: Integrate events and formations into analysis pipeline

**Files:**
- Modify: `backend/analysis.py`
- Test: `tests/test_analysis.py` (extend existing)

**Interfaces:**
- `analyze()` returns segments with `events`, `formations`, `tactics` arrays
- Actors get `formation_role` field
- Timeline JSON includes events, formations, tactics

- [ ] Write failing test for events in timeline output
- [ ] Run test to verify it fails
- [ ] Implement integration in analyze()
- [ ] Run test to verify it passes
- [ ] Commit

### Task 4: Timeline validation for events/formations/tactics

**Files:**
- Modify: `src/timeline.js`
- Test: `tests/timeline.test.js`

**Interfaces:**
- validate() accepts events, formations, tactics in segments
- layerAllows() supports 'events', 'formations', 'tactics'

- [ ] Write failing validation tests
- [ ] Run test to verify it fails
- [ ] Implement validation
- [ ] Run test to verify it passes
- [ ] Commit

### Task 5: Radar rendering for events, formations, tactics

**Files:**
- Modify: `src/draw.js`
- Test: visual verification

**Interfaces:**
- pitch() draws goal areas, penalty areas, center circle
- actors() draws formation-role-colored circles with numbers
- New: draw events (goal markers, corner flags, etc.)
- New: draw formation blocks (shaded zones)
- New: draw tactical markings (arrows, holes, traps)

- [ ] Implement radar rendering for events/formations/tactics
- [ ] Build and verify
- [ ] Commit

### Task 6: LLM tactical analysis integration

**Files:**
- Modify: `backend/llm.py` (tactical analysis prompt)
- Modify: `src/main.jsx` (tactical insights UI)
- Test: `tests/test_llm.py` (tactical analysis test)

**Interfaces:**
- `analyze_tactics(timeline, evidence) -> dict` with findings about defensive holes, traps, etc.
- UI panel showing tactical insights with evidence citations

- [ ] Write failing test for tactical analysis
- [ ] Run test to verify it fails
- [ ] Implement tactical analysis prompt and UI
- [ ] Run test to verify it passes
- [ ] Commit

### Task 7: Full-game end-to-end verification

**Files:**
- `docs/verification-evidence.md`
- Real Veo match: `data/veo/community-20240720.mp4`

**Interfaces:**
- Run full match analysis, verify JSON output, verify radar rendering
- Record durations, outputs, gaps

- [ ] Run full Veo match analysis
- [ ] Verify JSON output contains events, formations, tactics
- [ ] Verify radar renders with all overlays
- [ ] Record evidence and gaps
- [ ] Commit
