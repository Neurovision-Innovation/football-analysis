"""Validated application settings.

The application is a local single-user tool by default. Every limit is
explicit so a shared deployment can lower it without code changes.
"""
from dataclasses import dataclass, field
from pathlib import Path
import os
from typing import Mapping

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3
MIB = 1024 ** 2


def _positive(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


@dataclass(frozen=True)
class Settings:
    """Immutable limits and locations for one application instance."""

    root: Path
    data_dir: Path
    upload_limit: int = 20 * GIB
    api_limit: int = 8 * MIB
    storage_bytes: int = 100 * GIB
    chunk_limit: int = 8 * MIB
    max_pending: int = 3
    retention_hours: int = 24 * 7
    provider_hosts: frozenset[str] = field(default_factory=frozenset)
    auth_user: str = ""
    auth_password: str = ""

    def __post_init__(self):
        for name in ("upload_limit", "api_limit", "storage_bytes", "chunk_limit",
                     "max_pending", "retention_hours"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.chunk_limit > self.upload_limit:
            raise ValueError("The chunk limit cannot exceed the upload limit.")
        if bool(self.auth_user) != bool(self.auth_password):
            raise ValueError("Set both FOOTBALL_AUTH_USER and FOOTBALL_AUTH_PASSWORD, or neither.")
        if self.auth_password and len(self.auth_password) < 8:
            raise ValueError("FOOTBALL_AUTH_PASSWORD must contain at least 8 characters.")

    @classmethod
    def from_env(cls, root: Path | None = None, env: Mapping[str, str] | None = None) -> "Settings":
        values = os.environ if env is None else env
        base = (root or ROOT).resolve()
        data = Path(values.get("FOOTBALL_DATA", base / "data")).expanduser()
        if not data.is_absolute():
            data = base / data
        hosts = frozenset(
            host.strip().lower()
            for host in values.get("FOOTBALL_PROVIDER_HOSTS", "").split(",")
            if host.strip()
        )
        return cls(
            root=base,
            data_dir=data.resolve(),
            upload_limit=_positive(values, "FOOTBALL_UPLOAD_BYTES", 20 * GIB),
            api_limit=_positive(values, "FOOTBALL_API_BYTES", 8 * MIB),
            storage_bytes=_positive(values, "FOOTBALL_STORAGE_BYTES", 100 * GIB),
            chunk_limit=_positive(values, "FOOTBALL_CHUNK_BYTES", 8 * MIB),
            max_pending=_positive(values, "FOOTBALL_MAX_PENDING", 3),
            retention_hours=_positive(values, "FOOTBALL_RETENTION_HOURS", 24 * 7),
            provider_hosts=hosts,
            auth_user=values.get("FOOTBALL_AUTH_USER", "").strip(),
            auth_password=values.get("FOOTBALL_AUTH_PASSWORD", ""),
        )
