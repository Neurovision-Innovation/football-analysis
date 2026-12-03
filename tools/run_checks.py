"""Run the release gates and write a machine-readable check report."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = "neurovision.check-report"
VERSION = 1


@dataclass
class Check:
    """One command plus an optional artifact validator."""

    name: str
    argv: Sequence[str]
    validator: Callable[[Path], None] | None = None


def _output_limit(value: int) -> int:
    return max(1, int(value))


def _tail(output: str, limit: int) -> tuple[str, bool]:
    limit = _output_limit(limit)
    if len(output) <= limit:
        return output, False
    return output[-limit:], True


def _command_text(argv: Sequence[str]) -> str:
    return " ".join(str(part) for part in argv)


def run_checks(root: Path | str, checks: Sequence[Check] | None = None,
               timeout: float = 900, output_limit: int = 8000,
               runner: Callable[..., Any] = subprocess.run) -> dict:
    """Execute checks in order and fail closed on the first recorded failure."""
    root = Path(root).resolve()
    if checks is None:
        (root / "reports").mkdir(parents=True, exist_ok=True)
        checks = default_checks(root)
    else:
        checks = list(checks)
    entries = []
    for check in checks:
        started = time.monotonic()
        entry: dict[str, Any] = {
            "name": check.name,
            "command": _command_text(check.argv),
            "ok": False,
            "exit_code": None,
            "duration_ms": 0,
            "output_tail": "",
            "truncated": False,
            "detail": "",
        }
        try:
            completed = runner(
                [str(part) for part in check.argv],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            output = (completed.stdout or "") + (completed.stderr or "")
            entry["exit_code"] = completed.returncode
            entry["ok"] = completed.returncode == 0
            if not entry["ok"]:
                entry["detail"] = f"Command exited with {completed.returncode}."
            elif check.validator is not None:
                try:
                    check.validator(root)
                except Exception as exc:  # a missing artifact must fail the gate
                    entry["ok"] = False
                    entry["detail"] = f"{type(exc).__name__}: {exc}"
        except subprocess.TimeoutExpired:
            output = ""
            entry["detail"] = f"Timed out after {timeout} seconds."
        except OSError as exc:
            output = ""
            entry["detail"] = f"{type(exc).__name__}: {exc}"
        entry["output_tail"], entry["truncated"] = _tail(output, output_limit)
        entry["duration_ms"] = round((time.monotonic() - started) * 1000)
        entries.append(entry)
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "ok": all(entry["ok"] for entry in entries),
        "checks": entries,
    }


def _validate_timeline(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"CLI did not write {path.name}.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "neurovision.football-timeline":
        raise ValueError("CLI output has the wrong schema.")
    if payload.get("version") != 2:
        raise ValueError("CLI output has the wrong timeline version.")
    if not isinstance(payload.get("segments"), list):
        raise ValueError("CLI output has no segments list.")


def _npm() -> str:
    return shutil.which("npm.cmd") or shutil.which("npm") or "npm"


def default_checks(root: Path, python: str | None = None) -> list[Check]:
    python = python or sys.executable
    timeline = root / "reports" / "cli-timeline.json"

    def validate_cli(_root: Path) -> None:
        _validate_timeline(timeline)

    return [
        Check("python-compile", [python, "-m", "compileall", "-q", "backend", "tools"]),
        Check("python-tests", [python, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"]),
        Check("node-tests", [_npm(), "test"]),
        Check("frontend-build", [_npm(), "run", "build"]),
        Check("cli-analysis", [python, "-m", "backend.analysis",
                               str(root / "tests" / "fixtures" / "synthetic.mp4"),
                               "-o", str(timeline)], validate_cli),
        Check("release-manifest", [python, str(root / "tools" / "build_manifest.py"),
                                   "--metadata", str(root / "tests" / "fixtures" / "provenance.json"),
                                   "--output", str(root / "reports" / "manifest.json")]),
    ]


def _annotation(value: str) -> str:
    return (value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A"))[:6000]


def announce_failures(report: dict) -> None:
    """Expose failed checks as GitHub annotations when running in Actions."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    for entry in report["checks"]:
        if entry["ok"]:
            continue
        detail = entry["detail"] or "Check failed."
        output = (entry.get("output_tail") or "").strip()
        message = detail if not output else f"{detail}\n{output}"
        print(f"::error title={_annotation(entry['name'])}::{_annotation(message)}")


def write_report(path: Path | str, report: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run release gates and record the result.")
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--output", default=str(ROOT / "reports" / "checks.json"))
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--output-limit", type=int, default=8000)
    args = parser.parse_args(argv)
    report = run_checks(Path(args.root), timeout=args.timeout, output_limit=args.output_limit)
    output = write_report(args.output, report)
    announce_failures(report)
    for entry in report["checks"]:
        state = "ok" if entry["ok"] else "FAILED"
        print(f"{state:6} {entry['name']:18} {entry['duration_ms']:>7} ms")
        if not entry["ok"] and entry["detail"]:
            print(f"       {entry['detail']}")
    print(f"Wrote {output}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
