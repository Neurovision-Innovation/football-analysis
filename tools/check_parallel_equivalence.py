"""Compare parallel analysis output with the golden sequential timeline.

Actor IDs may legitimately differ across worker boundaries; positions,
timestamps and ball observations must match.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.pipeline import analyze_parallel  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "synthetic.mp4"
GOLDEN = json.loads((ROOT / "reports" / "golden-timeline.json").read_text(encoding="utf-8"))
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def frames_signature(timeline):
    rows = []
    for frame in timeline["segments"][0]["frames"]:
        players = sorted(
            tuple(p["image"]) for p in frame["players"].values() if p.get("image"))
        ball = tuple(frame["ball"]["image"]) if frame.get("ball") else None
        rows.append((frame["t"], players, ball))
    return rows


def main():
    started = time.perf_counter()
    timeline = analyze_parallel(FIXTURE, {"sampleHz": 6, "pitch": [105, 68]},
                                workers=WORKERS,
                                chunks_dir=str(ROOT / "reports" / "chunks-check"))
    elapsed = time.perf_counter() - started
    expected = frames_signature(GOLDEN)
    actual = frames_signature(timeline)
    problems = []
    if len(expected) != len(actual):
        problems.append(f"frame count {len(actual)} != {len(expected)}")
    for (t0, players0, ball0), (t1, players1, ball1) in zip(expected, actual):
        if t0 != t1:
            problems.append(f"timestamp {t1} != {t0}")
        if sorted(players0) != sorted(players1):
            problems.append(f"players differ at t={t0}: {players1} != {players0}")
        if ball0 != ball1:
            problems.append(f"ball differs at t={t0}: {ball1} != {ball0}")
    print(json.dumps({"workers": WORKERS, "seconds": round(elapsed, 2),
                      "frames": len(actual), "problems": problems[:8],
                      "problem_count": len(problems)}, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
