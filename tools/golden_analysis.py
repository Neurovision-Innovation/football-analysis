"""Capture or compare a golden timeline for the sequential analyzer.

Usage:
  python tools/golden_analysis.py capture            # writes reports/golden-timeline.json
  python tools/golden_analysis.py compare            # exits 0 when identical
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.analysis import analyze  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "synthetic.mp4"
GOLDEN = ROOT / "reports" / "golden-timeline.json"
OPTIONS = {"sampleHz": 6, "pitch": [105, 68]}


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "compare"
    timeline = analyze(FIXTURE, dict(OPTIONS))
    if mode == "capture":
        GOLDEN.write_text(json.dumps(timeline, indent=1, sort_keys=True), encoding="utf-8")
        print(f"captured {GOLDEN} ({GOLDEN.stat().st_size} bytes)")
        return 0
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    if timeline == expected:
        print("golden match: sequential analyzer output is unchanged")
        return 0
    def diff(a, b, path=""):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                yield from diff(a.get(key), b.get(key), f"{path}.{key}")
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b)):
                yield from diff(x, y, f"{path}[{i}]")
        elif a != b:
            yield f"{path}: {a!r} != {b!r}"
    differences = list(diff(timeline, expected))[:12]
    print(f"golden MISMATCH ({len(differences)}+ differences)")
    for row in differences:
        print(" ", row)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
