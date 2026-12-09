"""Profile the parallel pipeline phases on the synthetic fixture."""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import pipeline  # noqa: E402

FIXTURE = str(ROOT / "tests" / "fixtures" / "synthetic.mp4")
CHUNKS = ROOT / "reports" / "chunks-profile"


def main():
    import json  # noqa: E402
    from concurrent.futures import ProcessPoolExecutor  # noqa: E402

    for path in CHUNKS.glob("chunk-*.json"):
        path.unlink()

    t0 = time.perf_counter()
    width, height = pipeline._probe_size(FIXTURE)
    scale = min(1, 1280 / width, 960 / height)
    t1 = time.perf_counter()
    print(f"probe_size {t1 - t0:.2f}s")

    calibration = pipeline._auto_calibration(FIXTURE, width, height, scale, [105, 68], 0)
    t2 = time.perf_counter()
    print(f"auto_calibration {t2 - t1:.2f}s corners={bool(calibration)}")

    plan = pipeline.plan_segments(0, 8000, 3)
    tasks = [{"index": i, "path": FIXTURE, "options": {"sampleHz": 6, "pitch": [105, 68]},
              "calibration": calibration, "start_ms": low, "end_ms": high,
              "overlap_ms": 2000, "chunks_dir": str(CHUNKS),
              "fingerprint": pipeline._chunk_fingerprint(FIXTURE)}
             for i, (low, high) in enumerate(plan)]
    t3 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(pipeline.analyze_segment, tasks))
    t4 = time.perf_counter()
    print(f"pool total {t4 - t3:.2f}s")
    for row in results:
        print("  chunk", row)
    payloads = [json.loads((CHUNKS / f"chunk-{i}.json").read_text(encoding="utf-8"))
                for i in range(3)]
    frames, actors, votes, role_votes, ball = pipeline.merge_chunks(payloads)
    t5 = time.perf_counter()
    print(f"merge {t5 - t4:.2f}s frames={len(frames)} actors={len(actors)}")


if __name__ == "__main__":
    main()
