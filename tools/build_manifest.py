"""Build a machine-readable release manifest without inventing provenance.

The manifest describes what is actually in the workspace: source digests, the
regression media and timelines, configured limits, and supplied model/licence
and footage-permission records. Missing records stay explicit instead of being
silently treated as approved. Credential-shaped values are redacted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings
from backend.security import redact

SCHEMA = "neurovision.release-manifest"
VERSION = 1
MEDIA_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
SOURCE_GLOBS = (
    "backend/*.py",
    "src/*.js",
    "src/*.jsx",
    "src/*.css",
    "tools/*.py",
    "tools/*.ps1",
    "tests/*.py",
    "tests/*.js",
    "docs/*.md",
    "docs/**/*.md",
    "README.md",
    "ROADMAP.md",
    "TIMELINE.md",
    "package.json",
    "package-lock.json",
    "requirements.txt",
    "requirements-dev.txt",
    "vite.config.js",
    "index.html",
    "make_standalone.py",
)
LIMITATIONS = (
    "Synthetic fixtures are regression inputs, not production match evidence.",
    "Model accuracy, calibration quality and full-match scale require separate labeled runs.",
    "CUDA inference and provider compatibility require hardware-specific receipts.",
    "Multi-tenant authentication is not implemented; the default boundary is loopback.",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _source_files(root: Path) -> list[Path]:
    found: dict[str, Path] = {}
    for pattern in SOURCE_GLOBS:
        for path in root.glob(pattern):
            if path.is_file():
                found[_relative(root, path)] = path
    return [found[key] for key in sorted(found)]


def _git_state(root: Path) -> dict[str, Any]:
    if not (root / ".git").exists():
        return {"revision": None, "dirty": None}
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root, capture_output=True, text=True, timeout=5, check=False,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None}
    return {
        "revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def _timeline_entries(root: Path, paths: Sequence[Path] | None = None) -> list[dict]:
    if paths is None:
        paths = sorted((root / "tests" / "fixtures").glob("*.json"))
    entries = []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict) or payload.get("schema") != "neurovision.football-timeline":
            continue
        source = payload.get("source", {})
        has_identity = bool(
            isinstance(source, dict)
            and (source.get("sha256") or source.get("fingerprint"))
        )
        entries.append(redact({
            "path": _relative(root, path),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "schema": payload.get("schema"),
            "version": payload.get("version"),
            "title": payload.get("title"),
            "source": source,
            "identity": {
                "state": "present" if has_identity else "missing",
                "basis": ("Timeline records a full or sampled source digest."
                          if has_identity else
                          "Timeline records no full digest or sampled fingerprint."),
            },
            "pitch": payload.get("pitch"),
            "teams": payload.get("teams", []),
            "calibration": payload.get("calibration"),
        }))
    return entries


def _permission(metadata: Mapping[str, Any] | None) -> dict:
    if metadata:
        permission = metadata.get("permission")
        if isinstance(permission, dict) and str(permission.get("state", "")).strip():
            return redact(dict(permission))
        if isinstance(permission, str) and permission.strip():
            return {"state": "recorded", "basis": permission.strip()}
    return {
        "state": "missing",
        "basis": "No footage permission was recorded for this file.",
    }


def _media_entries(root: Path, timelines: list[dict],
                   metadata: Mapping[str, Mapping[str, Any]]) -> list[dict]:
    fixtures = root / "tests" / "fixtures"
    timelines_by_source: dict[str, list[str]] = {}
    for timeline in timelines:
        source = timeline.get("source") or {}
        source_sha = source.get("sha256") if isinstance(source, dict) else None
        if isinstance(source_sha, str):
            timelines_by_source.setdefault(source_sha, []).append(timeline["path"])
    entries = []
    if not fixtures.is_dir():
        return entries
    for path in sorted(item for item in fixtures.rglob("*") if item.is_file()):
        if path.suffix.lower() not in MEDIA_SUFFIXES:
            continue
        relative = _relative(root, path)
        record = metadata.get(relative, {})
        digest = sha256_file(path)
        linked = set(timelines_by_source.get(digest, []))
        declared = record.get("timelines") or record.get("timeline")
        if isinstance(declared, str):
            declared = [declared]
        if isinstance(declared, (list, tuple)):
            linked.update(str(item) for item in declared)
        entries.append(redact({
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": digest,
            "permission": _permission(record),
            "license": record.get("license", {"state": "missing"}),
            "timelines": sorted(linked),
        }))
    return entries


def _model_entries(root: Path, models: Sequence[Mapping[str, Any] | str] | None,
                   env: Mapping[str, str]) -> list[dict]:
    if models is None:
        configured = str(env.get("FOOTBALL_YOLO_MODEL", "")).strip()
        models = [{"path": configured, "license": env.get("FOOTBALL_MODEL_LICENSE")}] if configured else []
    entries = []
    for item in models:
        model = {"path": item} if isinstance(item, str) else dict(item)
        raw_path = str(model.get("path", "")).strip()
        if not raw_path:
            continue
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = root / candidate
        available = candidate.is_file()
        license_value = model.get("license")
        if not license_value:
            license_value = {
                "state": "missing",
                "basis": "No model license was recorded for this file.",
            }
        entries.append(redact({
            "path": _relative(root, candidate) if candidate.is_relative_to(root) else raw_path,
            "available": available,
            "sha256": sha256_file(candidate) if available else None,
            "bytes": candidate.stat().st_size if available else None,
            "license": license_value,
        }))
    return entries


def _configuration(settings: Settings) -> dict:
    return {
        "upload_limit": settings.upload_limit,
        "api_limit": settings.api_limit,
        "storage_bytes": settings.storage_bytes,
        "chunk_limit": settings.chunk_limit,
        "max_pending": settings.max_pending,
        "retention_hours": settings.retention_hours,
        "provider_hosts": sorted(settings.provider_hosts),
        "trust_boundary": "loopback-single-user",
    }


def build_manifest(root: Path | str | None = None, *, settings: Settings | None = None,
                   media_metadata: Mapping[str, Mapping[str, Any]] | None = None,
                   models: Sequence[Mapping[str, Any] | str] | None = None,
                   timeline_paths: Sequence[Path] | None = None,
                   env: Mapping[str, str] | None = None,
                   extra: Mapping[str, Any] | None = None) -> dict:
    """Return a deterministic manifest for the supplied workspace."""
    root = Path(root).resolve() if root is not None else ROOT
    env = {} if env is None else env
    settings = settings or Settings.from_env(root=root, env=env)
    timelines = _timeline_entries(root, timeline_paths)
    media = _media_entries(root, timelines, media_metadata or {})
    models = _model_entries(root, models, env)
    limitations = list(LIMITATIONS)
    missing_permissions = [entry["path"] for entry in media
                           if entry["permission"]["state"] == "missing"]
    if missing_permissions:
        limitations.append("Footage permission is missing for: " + ", ".join(missing_permissions) + ".")
    missing_licenses = [entry["path"] for entry in models
                        if isinstance(entry["license"], dict)
                        and entry["license"].get("state") == "missing"]
    if missing_licenses:
        limitations.append("Model license is missing for: " + ", ".join(missing_licenses) + ".")
    manifest = {
        "schema": SCHEMA,
        "version": VERSION,
        "source": {
            **_git_state(root),
            "files": [
                {"path": _relative(root, path), "sha256": sha256_file(path)}
                for path in _source_files(root)
            ],
        },
        "configuration": _configuration(settings),
        "timelines": timelines,
        "media": media,
        "models": models,
        "limitations": limitations,
    }
    if extra:
        manifest["context"] = redact(dict(extra))
    return redact(manifest)


def write_manifest(path: Path | str, manifest: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)
    return path


def _load_metadata(path: str | None) -> dict:
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Metadata must be a JSON object keyed by relative path.")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the release provenance manifest.")
    parser.add_argument("--root", default=str(ROOT), help="Workspace root.")
    parser.add_argument("--output", default=str(ROOT / "reports" / "manifest.json"))
    parser.add_argument("--metadata", help="JSON object of per-footage permission/licence records.")
    parser.add_argument("--permission", action="append", default=[],
                        metavar="PATH=STATE", help="Record a footage permission state.")
    parser.add_argument("--model", action="append", default=[],
                        help="Model path to include; repeat for multiple models.")
    parser.add_argument("--model-license", help="License identifier for --model entries.")
    args = parser.parse_args(argv)

    metadata = _load_metadata(args.metadata)
    for item in args.permission:
        if "=" not in item:
            parser.error("--permission expects PATH=STATE")
        relative, state = item.split("=", 1)
        metadata.setdefault(relative, {})["permission"] = {"state": state, "basis": "operator record"}
    models = [{"path": path, "license": args.model_license} for path in args.model]
    manifest = build_manifest(Path(args.root), media_metadata=metadata,
                              models=models if args.model else None)
    output = write_manifest(args.output, manifest)
    print(f"Wrote {output}")
    print(f"Source files: {len(manifest['source']['files'])}; media: {len(manifest['media'])}; "
          f"timelines: {len(manifest['timelines'])}; limitations: {len(manifest['limitations'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
