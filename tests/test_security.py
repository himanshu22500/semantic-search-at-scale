"""API keys, the rate limiter and request limits: units, then over HTTP."""

from __future__ import annotations

import contextlib
import logging
import threading

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from semsearch.config import Settings
from semsearch.security import APIKeys, RateLimiter, presented_key

QUERY = "espresso coffee pressure"
USER = {"X-API-Key": "user-key"}
ADMIN = {"X-API-Key": "admin-key"}
KEYS = {"api_keys": ["user-key"], "admin_api_keys": ["admin-key"]}


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


# --- keys ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("headers", "key"),
    [
        ({"x-api-key": "k1"}, "k1"),
        ({"x-api-key": " k1 "}, "k1"),
        ({"authorization": "Bearer k2"}, "k2"),
        ({"authorization": "bearer   k2"}, "k2"),
        ({"x-api-key": "k1", "authorization": "Bearer k2"}, "k1"),
        ({"authorization": "Basic dXNlcjpwYXNz"}, None),
        ({"authorization": "Bearer "}, None),
        ({}, None),
    ],
)
def test_presented_key(headers, key):
    assert presented_key(headers) == key


def test_api_keys():
    keys = APIKeys(["user-key"], ["admin-key"])
    assert keys.enabled and keys.has_admin
    user, admin = keys.check("user-key"), keys.check("admin-key")
    assert user is not None and not user.admin
    assert admin is not None and admin.admin
    assert user.id != admin.id
    assert "user-key" not in user.id  # ids end up in logs and memory
    for wrong in ["", None, "user-key ", "USER-KEY", "user", "ключ"]:
        assert keys.check(wrong) is None
    assert not APIKeys().enabled
    assert APIKeys(admin_keys=["a"]).enabled


# --- rate limiter -------------------------------------------------------------


def test_bucket_allows_a_burst_then_refills():
    clock = Clock()
    limiter = RateLimiter(rate=2.0, burst=3, clock=clock)
    assert [limiter.acquire("a") for _ in range(3)] == [0.0, 0.0, 0.0]
    assert limiter.acquire("a") == pytest.approx(0.5)  # one token at 2/s
    assert limiter.acquire("b") == 0.0  # buckets are per client
    clock.now += 0.5
    assert limiter.acquire("a") == 0.0
    assert limiter.acquire("a") > 0
    clock.now += 60
    assert [limiter.acquire("a") for _ in range(3)] == [0.0, 0.0, 0.0]


def test_zero_rate_is_off():
    limiter = RateLimiter(rate=0, burst=1)
    assert not limiter.enabled
    assert all(limiter.acquire("a") == 0.0 for _ in range(1000))
    assert len(limiter) == 0


def test_idle_buckets_are_evicted():
    clock = Clock()
    limiter = RateLimiter(rate=10.0, burst=10, clock=clock)  # refills in 1 s
    for i in range(100):
        limiter.acquire(f"ip:{i}")
    assert len(limiter) == 100
    clock.now += 1.5
    limiter.acquire("late")
    assert len(limiter) == 1


def test_bucket_count_is_bounded():
    limiter = RateLimiter(rate=1.0, burst=5, max_clients=50, clock=Clock())
    for i in range(1000):
        limiter.acquire(f"ip:{i}")
    assert len(limiter) == 50


def test_limiter_is_thread_safe():
    limiter = RateLimiter(rate=1.0, burst=50, clock=Clock())  # time stands still
    allowed = []

    def worker():
        allowed.extend(limiter.acquire("shared") == 0.0 for _ in range(100))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(allowed) == 50


# --- over HTTP ----------------------------------------------------------------


@pytest.fixture(autouse=True)
def _restore_logging():
    """create_app() installs its own root log handler; put pytest's back."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.fixture
def make_client(engine, monkeypatch):
    """``make_client(**settings)``: a started app over the tiny corpus."""
    pytest.importorskip("semsearch.updates")  # api.py imports it
    from semsearch.api import create_app

    monkeypatch.setattr("semsearch.api.upsert_documents", lambda c, d, e: {"n": 1})
    monkeypatch.setattr(engine, "refresh", lambda: None, raising=False)
    with contextlib.ExitStack() as stack:

        def make(**overrides) -> TestClient:
            overrides.setdefault("api_keys", [])
            overrides.setdefault("admin_api_keys", [])
            overrides.setdefault("rate_limit_rps", 0)
            settings = Settings(_env_file=None, **overrides)
            return stack.enter_context(TestClient(create_app(engine, settings)))

        yield make


def _get(client, headers=None, **params):
    return client.get("/api/search", params={"q": QUERY, **params}, headers=headers)


def test_auth_rejects_a_missing_or_wrong_key(make_client):
    client = make_client(**KEYS)
    missing = _get(client)
    assert missing.status_code == 401
    assert missing.json()["detail"] == "missing API key"
    assert missing.headers["WWW-Authenticate"] == "Bearer"
    wrong = _get(client, headers={"X-API-Key": "nope"})
    assert wrong.status_code == 401
    assert wrong.json()["detail"] == "invalid API key"
    assert _get(client, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/api/collection").status_code == 401


def test_auth_accepts_a_right_key(make_client):
    client = make_client(**KEYS)
    assert _get(client, headers=USER).status_code == 200
    assert _get(client, headers={"Authorization": "Bearer user-key"}).status_code == 200
    assert _get(client, headers=ADMIN).status_code == 200  # admins may search
    assert client.get("/api/collection", headers=USER).status_code == 200


def test_probes_metrics_and_the_ui_need_no_key(make_client):
    client = make_client(**KEYS)
    for path in ["/healthz", "/readyz", "/metrics", "/"]:
        assert client.get(path).status_code == 200, path


def test_writes_need_an_admin_key(make_client):
    client = make_client(**KEYS)
    body = {"documents": [{"doc_id": "n1", "text": "new"}]}
    assert client.post("/api/documents", json=body).status_code == 401
    forbidden = client.post("/api/documents", json=body, headers=USER)
    assert forbidden.status_code == 403
    assert "admin" in forbidden.json()["detail"]
    deleted = client.post(
        "/api/documents/delete", json={"doc_ids": ["d1"]}, headers=USER
    )
    assert deleted.status_code == 403
    assert client.post("/api/documents", json=body, headers=ADMIN).status_code == 200


def test_without_keys_search_is_open_and_writes_are_off(make_client):
    client = make_client()
    assert _get(client).status_code == 200
    body = {"documents": [{"doc_id": "n1", "text": "new"}]}
    refused = client.post("/api/documents", json=body)
    assert refused.status_code == 403
    assert "SEMSEARCH_ADMIN_API_KEYS" in refused.json()["detail"]


def test_auth_off_logs_a_warning(make_client, capsys):
    make_client()
    assert "no API keys configured" in capsys.readouterr().err
    make_client(**KEYS)
    assert "no API keys configured" not in capsys.readouterr().err


def test_rate_limit_returns_429_with_retry_after(make_client):
    client = make_client(rate_limit_rps=0.1, rate_limit_burst=2, **KEYS)
    rejected = REGISTRY.get_sample_value("semsearch_rate_limited_total") or 0.0
    assert _get(client, headers=USER).status_code == 200
    assert _get(client, headers=USER).status_code == 200
    limited = _get(client, headers=USER)
    assert limited.status_code == 429
    assert 1 <= int(limited.headers["Retry-After"]) <= 10
    assert REGISTRY.get_sample_value("semsearch_rate_limited_total") == rejected + 1
    # each key has its own bucket; probes are never limited
    assert _get(client, headers=ADMIN).status_code == 200
    assert client.get("/readyz").status_code == 200


def test_rate_limit_by_client_ip_without_auth(make_client):
    client = make_client(rate_limit_rps=0.1, rate_limit_burst=1)
    assert _get(client).status_code == 200
    assert _get(client).status_code == 429


def test_rate_limit_off(make_client):
    client = make_client(rate_limit_rps=0, rate_limit_burst=1)
    assert all(_get(client, mode="bm25").status_code == 200 for _ in range(20))


ORIGIN = "https://search.example.org"


def test_cors_on(make_client):
    client = make_client(cors_origins=[ORIGIN], **KEYS)
    preflight = client.options(
        "/api/search",
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "X-API-Key",
        },
    )
    assert preflight.status_code == 200  # no key needed for a preflight
    assert preflight.headers["access-control-allow-origin"] == ORIGIN
    response = _get(client, headers={"Origin": ORIGIN, **USER})
    assert response.headers["access-control-allow-origin"] == ORIGIN
    assert "X-Request-ID" in response.headers["access-control-expose-headers"]
    # errors carry the header too, so the browser can read them
    denied = _get(client, headers={"Origin": ORIGIN})
    assert denied.status_code == 401
    assert denied.headers["access-control-allow-origin"] == ORIGIN
    other = _get(client, headers={"Origin": "https://evil.example", **USER})
    assert "access-control-allow-origin" not in other.headers


def test_cors_off(make_client):
    client = make_client()
    response = _get(client, headers={"Origin": ORIGIN})
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_oversized_bodies_are_413(make_client):
    client = make_client(max_body_bytes=1024)
    big = {"q": QUERY, "source": ["x" * 2000]}
    assert client.post("/api/search", json=big).status_code == 413
    # sent chunked, without a Content-Length: caught while reading
    chunked = client.post(
        "/api/search",
        content=iter([b'{"q": "' + b"x" * 700, b"x" * 700 + b'"}']),
        headers={"Content-Type": "application/json"},
    )
    assert chunked.status_code == 413
    small = client.post("/api/search", json={"q": QUERY})
    assert small.status_code == 200
