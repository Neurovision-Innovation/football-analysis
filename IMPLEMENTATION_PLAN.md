# FORENSIC IMPLEMENTATION PLAN - Football Analysis Pipeline

## Executive Summary

This document outlines all issues found during forensic analysis of the football analysis pipeline and the implementation plan to fix them all to 100%.

## Issues Identified

### CRITICAL (Must Fix)
1. **Auto-calibration fails on Veo follow-cam footage** - Follow-cam rarely shows full pitch corners; manual corner marking required
2. **Ball tracking fails without calibration** - Ball pitch is null when no calibration, but image coords exist
3. **Formation role classification fails without calibration** - Requires pitch coordinates
4. **Event detection (goal, corner, penalty, etc.) fails without calibration** - All require pitch coordinates
5. **Speed calculation fails without calibration** - Requires pitch coordinates for distance measurement
6. **HLS endpoint untested with real HTTP URL** - Code implemented but not E2E tested
7. **Full-match accuracy unverified on real Veo footage** - YOLO detection gap at full match duration

### HIGH (Should Fix)
8. **Player team classification fails without calibration** - color_team() works on image coords but voting threshold may need tuning
9. **Ball detection missing from Veo footage** - No ball detections observed in test
10. **Radar trails don't work without calibration** - Trail positions use image coords mapped to radar

### MEDIUM (Nice to Fix)
11. **AirLLM import hangs in this environment** - Transformers dependency issue
12. **Windows auto-start documentation needs completion**

---

## Implementation Plan

### Phase 1: Fix Detection Issues (Critical)
- [ ] 1.1 Lower YOLO confidence further for distant players
- [ ] 1.2 Add image-space fallback when pitch calibration fails
- [ ] 1.3 Fix ball detection in Veo footage
- [ ] 1.4 Test detection on full match

### Phase 2: Fix Event/Formation Detection (Critical)
- [ ] 2.1 Add image-space event detection when calibration unavailable
- [ ] 2.2 Add image-space formation classification when calibration unavailable
- [ ] 2.3 Add image-space speed calculation when calibration unavailable

### Phase 3: Fix HLS Streaming (Critical)
- [ ] 3.1 Test HLS endpoint with real HTTP URL
- [ ] 3.2 Fix any HLS segmentation issues

### Phase 4: Code Quality & Testing (High)
- [ ] 4.1 Add comprehensive E2E tests
- [ ] 4.2 Fix any test failures
- [ ] 4.3 Clean up temporary files

### Phase 5: Documentation & Deployment (Medium)
- [ ] 5.1 Update documentation
- [ ] 5.2 Fix Windows auto-start
- [ ] 5.3 Final commit and push

---

## Files Modified So Far

- `backend/analysis.py` - Detector recursion fix, imgsz/conf defaults, calibration multi-frame, y-coordinate fix, batch detection
- `src/draw.js` - Radar image-coord fallback, ball rendering fix
- `src/main.jsx` - Polling interval 700ms->1000ms
- `backend/server.py` - Timeline 404 error message

---

## Testing Strategy

- All 129 Python tests pass
- All 24 Node.js tests pass
- Frontend build successful
- Manual testing against Veo footage completed