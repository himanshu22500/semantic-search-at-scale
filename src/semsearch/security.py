"""API-key auth, per-client rate limiting and request-body limits.

Keys are compared in constant time against every configured key, so response
timing reveals nothing about how close a guess was. The rate limiter is an
in-process token bucket per client: exact for one server process; with several
workers each process enforces the limit on its own (put a shared limiter in the
reverse proxy for one global limit).
"""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send


@dataclass(frozen=True)
class Principal:
    """Who is calling: an id to rate-limit by, and whether they may write."""

    id: str
    admin: bool = False


def presented_key(headers: Mapping[str, str]) -> str | None:
    """The key in ``X-API-Key``, else in ``Authorization: Bearer <key>``."""
    key = (headers.get("x-api-key") or "").strip()
    if key:
        return key
    scheme, _, token = (headers.get("authorization") or "").strip().partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        return token.strip()
    return None


def fingerprint(key: str) -> str:
    """A stable id for a key that is safe to keep in memory or write to logs."""
    return hashlib.sha256(key.encode()).hexdigest()[:16]


class APIKeys:
    """The configured keys. With none configured, auth is off."""

    def __init__(self, keys: Iterable[str] = (), admin_keys: Iterable[str] = ()):
        self._keys = [k.encode() for k in keys if k]
        self._admin = [k.encode() for k in admin_keys if k]

    @property
    def enabled(self) -> bool:
        return bool(self._keys or self._admin)

    @property
    def has_admin(self) -> bool:
        return bool(self._admin)

    def check(self, key: str | None) -> Principal | None:
        """The caller a key belongs to, or ``None``. Every configured key is
        compared, with no early exit, so timing doesn't say which one matched."""
        if not key:
            return None
        supplied = key.encode()
        admin = user = False
        for candidate in self._admin:
            admin |= hmac.compare_digest(supplied, candidate)
        for candidate in self._keys:
            user |= hmac.compare_digest(supplied, candidate)
        if not (admin or user):
            return None
        return Principal(id=f"key:{fingerprint(key)}", admin=admin)


class RateLimiter:
    """A token bucket per client: ``rate`` tokens a second, at most ``burst``.

    Memory stays bounded: a bucket idle long enough to have refilled is the
    same as no bucket, so it is dropped; beyond ``max_clients`` the least
    recently seen go first. Safe to call from any thread or the event loop.
    """

    def __init__(
        self,
        rate: float,
        burst: int,
        *,
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.rate = rate
        self.burst = burst
        self.max_clients = max_clients
        self._clock = clock
        self._refill_s = burst / rate if rate > 0 else 0.0
        # client -> (tokens, last seen), least recently seen first
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.rate > 0

    def __len__(self) -> int:
        return len(self._buckets)

    def acquire(self, client: str) -> float:
        """Take a token: 0 when allowed, else the seconds until one is free."""
        if not self.enabled:
            return 0.0
        with self._lock:
            now = self._clock()
            tokens, last = self._buckets.pop(client, (float(self.burst), now))
            self._evict(now)
            tokens = min(float(self.burst), tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._buckets[client] = (tokens - 1, now)
                return 0.0
            self._buckets[client] = (tokens, now)
            return (1 - tokens) / self.rate

    def _evict(self, now: float) -> None:
        while self._buckets:
            _, last = next(iter(self._buckets.values()))
            if now - last < self._refill_s and len(self._buckets) < self.max_clients:
                return
            self._buckets.popitem(last=False)


class BodyLimitMiddleware:
    """413 for request bodies over ``max_bytes``: up front from Content-Length,
    and while reading, for bodies sent without one (chunked)."""

    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        detail = f"request body is larger than {self.max_bytes} bytes"
        length = Headers(scope=scope).get("content-length", "")
        if length.isdigit() and int(length) > self.max_bytes:
            await JSONResponse({"detail": detail}, status_code=413)(
                scope, receive, send
            )
            return
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    # FastAPI re-raises an HTTPException from the body read
                    raise HTTPException(413, detail)
            return message

        await self.app(scope, limited_receive, send)
