"""Trust boundaries: egress policy, audit redaction and request size caps."""
import ipaddress
import json
import re
import socket
import time
from pathlib import Path
from threading import Lock
from typing import Any, Iterable
from urllib.parse import urlsplit

SECRET_KEY = re.compile(r"(?i)(api[_-]?key|authorization|token|secret|password|cookie|credential)")
LOCAL_NAMES = re.compile(r"(?i)(^localhost$|\.localhost$|\.local$|\.internal$|^metadata\.google\.internal$)")


class EgressError(ValueError):
    """Raised when a provider URL leaves the permitted network boundary."""


def _addresses(host: str) -> list[ipaddress._BaseAddress]:
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise EgressError("The provider host could not be resolved.") from exc
    result = []
    for info in infos:
        try:
            result.append(ipaddress.ip_address(info[4][0].split("%", 1)[0]))
        except ValueError:
            continue
    if not result:
        raise EgressError("The provider host has no usable address.")
    return result


class EgressPolicy:
    """Allow loopback HTTP, public HTTPS, and explicitly listed LAN hosts.

    DNS rebinding is not fully solved here: hostnames are resolved once before
    the request. Keep the explicit host list small and prefer HTTPS off-LAN.
    """

    def __init__(self, allow_hosts: Iterable[str] = ()):
        self.allow_hosts = frozenset(
            str(host).strip().lower() for host in allow_hosts if str(host).strip()
        )

    def check(self, url: str) -> str:
        parsed = urlsplit(str(url).strip())
        host = (parsed.hostname or "").lower()
        if (parsed.scheme not in {"http", "https"} or not host
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise EgressError("Use a provider base URL without credentials, query or fragment.")
        if host in self.allow_hosts:
            return host
        if LOCAL_NAMES.search(host):
            if parsed.scheme != "https":
                return host
            raise EgressError("Local provider names require an explicit host allowance.")
        addresses = _addresses(host)
        loopback = all(address.is_loopback for address in addresses)
        if loopback:
            return host
        if parsed.scheme != "https":
            raise EgressError("Plain HTTP is limited to loopback. Add the LAN host explicitly or use HTTPS.")
        if not all(address.is_global for address in addresses):
            raise EgressError("Private or link-local provider addresses need an explicit host allowance.")
        return host


def redact(value: Any) -> Any:
    """Remove credential-shaped keys and bearer tokens from a record."""
    if isinstance(value, dict):
        return {
            key: ("[redacted]" if SECRET_KEY.search(str(key)) else redact(item))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if isinstance(value, str):
        return re.sub(r"(?i)(bearer\s+)[^\s]+", r"\1[redacted]", value)
    return value


# Backwards-compatible private name used by the audit log.
_redact = redact


class AuditLog:
    """Append-only JSONL audit trail that never fails the caller."""

    def __init__(self, path: Path | None):
        self.path = path
        self.lock = Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event: str, **fields: Any) -> None:
        if self.path is None:
            return
        record = {"ts": round(time.time(), 3), "event": event, **_redact(fields)}
        try:
            with self.lock, self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError:
            # Auditing is best effort; losing a line must not break a request.
            pass


class BodyTooLarge(Exception):
    pass


async def _reject(send, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    await send({
        "type": "http.response.start",
        "status": 413,
        "headers": [(b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode())],
    })
    await send({"type": "http.response.body", "body": body})


class BodyLimitMiddleware:
    """Reject oversized API bodies before the application buffers them."""

    def __init__(self, app, api_limit: int = 8 * 1024 ** 2, upload_limit: int = 20 * 1024 ** 3):
        self.app = app
        self.api_limit = api_limit
        self.upload_limit = upload_limit

    def _limit(self, path: str) -> int:
        return self.upload_limit if path == "/api/jobs" or path.startswith("/api/uploads/") else self.api_limit

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        limit = self._limit(path)
        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                if int(declared) > limit:
                    return await _reject(send, "Request body exceeds the configured limit.")
            except ValueError:
                return await _reject(send, "Invalid Content-Length header.")
        received = 0
        started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise BodyTooLarge()
            return message

        async def tracking_send(message):
            nonlocal started
            if message.get("type") == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except BodyTooLarge:
            if not started:
                await _reject(send, "Request body exceeds the configured limit.")
