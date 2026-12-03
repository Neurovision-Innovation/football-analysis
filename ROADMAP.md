# Implementation roadmap

## Available

The local web application can ingest video, run a people detector, import and edit timed JSON, draw synchronized video and radar overlays, and report supported position and speed observations. Synthetic media is a regression fixture. The worker supports an optional user-supplied YOLO model and reviewed calibration for a fixed wide camera.

Stage S0 (reproducible local baseline) is implemented: CI runs the Python and Node suites, production build, CLI analysis and manifest generation on Ubuntu and Windows; `reports/checks.json` records each result. Stage S1 (durable source and job pipeline) is implemented locally: resumable uploads, persistent job records, cancellation, retry, restart recovery, retention cleanup, request/storage limits, provider egress policy, redacted audit logging and sampled source identity with mismatch suppression. These checks use synthetic fixtures. Real footage, calibrated model quality and hardware receipts remain external gates.

## Next milestones and acceptance criteria

1. **Moving-camera calibration.** Fit a pitch-to-image transform per supported shot from visible line and landmark candidates. Store camera footprint and confidence with each valid time range. Check held-out landmark error, suppress metric claims where scale or orientation is unresolved, and verify independent Veo recordings after pan, zoom and cuts.
2. **Ball and player tracking.** Validate a licensed football model against near, distant, occluded and off-camera examples. Track the ball independently, record uncertainty, and retain image-only observations when its world position cannot be established. Measure identity continuity and support reviewed kit, shirt and role corrections.
3. **Tactical candidates.** Extract evidence-linked passes, possession changes and shape candidates from valid observations. Use the JSON timeline for role-linked transitions and for coach revisions. Keep suggested routes distinct from observed passes and avoid drawing uncovered areas outside camera coverage.
4. **Full-match validation.** Test an unseen continuous Veo match, separate matches from other grounds and camera conditions, and an independent non-Veo source. Measure playback alignment, detector and calibration performance, queue recovery, and coverage. Report unmeasured intervals instead of estimating missing match evidence.

Keep match media, team data, model weights and credentials out of repository history.

Production priorities, test gates and a coding-agent brief are in the [forensic implementation plan](docs/forensic-implementation-plan.md).
