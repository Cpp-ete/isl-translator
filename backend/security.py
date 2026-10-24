"""Optional access control, request-size limits and structured (JSON) logging.

Access control is off unless ISL_ACCESS_CODE or ISL_ACCESS_TOKENS is set. When on, every /api route
except /api/health and /api/login needs the code, sent as the "X-Access-Code" header or the
"isl_access" cookie set by /api/login. Codes are compared in constant time and a client that sends
too many wrong codes is locked out for a while (HTTP 429).
"""
from __future__ import annotations

import hmac
import json
import logging
import sys
import threading
import time

from . import config

OPEN_PATHS = {"/api/health", "/api/login"}
COOKIE = "isl_access"


class JsonFormatter(logging.Formatter):
    """One JSON object per line. Callers only pass non-personal fields (no IPs, names, text or landmarks)."""

    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": round(record.created, 3), "level": record.levelname.lower(), "event": record.getMessage()}
        out.update(getattr(record, "fields", {}))
        if record.exc_info:
            out["error"] = record.exc_info[0].__name__ if record.exc_info[0] else "error"
        return json.dumps(out)


def setup_logging() -> logging.Logger:
    log = logging.getLogger("isl")
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(JsonFormatter())
        log.addHandler(h)
        log.propagate = False
    log.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))
    return log


def check_code(code: str | None, codes: list[str]) -> bool:
    """Constant-time check of ``code`` against every configured code (no early exit)."""
    if not code:
        return False
    ok = False
    for c in codes:
        ok |= hmac.compare_digest(code.encode("utf-8"), c.encode("utf-8"))
    return ok


class FailureLimiter:
    """Counts wrong access codes per client; after ``max_failures`` the client is locked out."""

    def __init__(self, max_failures: int, lock_seconds: int):
        self.max, self.lock = max_failures, lock_seconds
        self._fails: dict[str, list[float]] = {}
        self._mx = threading.Lock()

    def locked(self, client: str) -> float:
        """Seconds the client still has to wait (0 = not locked)."""
        now = time.time()
        with self._mx:
            recent = [t for t in self._fails.get(client, []) if now - t < self.lock]
            self._fails[client] = recent
            if len(recent) >= self.max:
                return round(self.lock - (now - recent[-self.max]), 1)
        return 0.0

    def fail(self, client: str) -> None:
        with self._mx:
            self._fails.setdefault(client, []).append(time.time())
            if len(self._fails) > 10_000:                     # bound memory under a flood of clients
                self._fails = dict(list(self._fails.items())[-5_000:])

    def reset(self, client: str) -> None:
        with self._mx:
            self._fails.pop(client, None)


class BodyLimit:
    """ASGI middleware: reject request bodies above the limit with 413, also when no Content-Length is sent."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        limit = (config.MAX_UPLOAD_MB * 1024 * 1024 if path == "/api/import" else config.MAX_JSON_KB * 1024)
        headers = dict(scope.get("headers") or [])
        try:
            declared = int(headers.get(b"content-length", b"0") or 0)
        except ValueError:
            declared = 0
        if declared > limit:
            return await _too_large(send, limit)
        seen = 0

        async def counted():
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > limit:
                    raise _TooLarge()
            return msg

        try:
            await self.app(scope, counted, send)
        except _TooLarge:
            await _too_large(send, limit)


class _TooLarge(Exception):
    pass


async def _too_large(send, limit: int) -> None:
    body = json.dumps({"detail": f"request body too large (limit {limit // 1024} KB)"}).encode()
    await send({"type": "http.response.start", "status": 413,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})
