"""Closed-loop HTTP load test against a running ``semsearch serve``.

For each (mode, concurrency), ``concurrency`` asyncio workers share one
``httpx.AsyncClient``; each sends its next query as soon as the previous one
answers. The first ``warmup`` seconds are discarded. A request counts when it
completes inside the measured window, so QPS is successful completions per
measured second, and latency is what the client saw, end to end. The server's
own stage timings (``timings_ms`` in each response) are averaged alongside.
"""

from __future__ import annotations

import asyncio
import itertools
import random
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from semsearch.bench.common import (
    latency_summary,
    load_queries,
    mean_stages,
    metadata,
    split_mode,
)
from semsearch.collection import Collection

MAX_QUERY_CHARS = 512  # the API rejects longer queries


@dataclass
class Sample:
    """One request: when it started and ended (``perf_counter`` seconds), the
    HTTP status (``None`` if no response) and what went wrong, if anything."""

    start: float
    end: float
    status: int | None
    error: str | None = None
    timings: dict[str, float] | None = None

    @property
    def ok(self) -> bool:
        return self.status == 200 and self.error is None

    @property
    def latency_ms(self) -> float:
        return (self.end - self.start) * 1000


def summarize(samples: Sequence[Sample], seconds: float) -> dict[str, Any]:
    """Counts, QPS (successful requests per second), client latency of the
    successful requests and the server's mean stage timings."""
    ok = [s for s in samples if s.ok]
    latencies = [s.latency_ms for s in ok]
    statuses = Counter(str(s.status) for s in samples if s.status is not None)
    errors = Counter(s.error for s in samples if s.error is not None)
    latency = latency_summary(latencies, (50, 95, 99))
    latency["max"] = round(max(latencies), 3) if latencies else 0.0
    return {
        "count": len(samples),
        "ok": len(ok),
        "errors": len(samples) - len(ok),
        "status_codes": dict(sorted(statuses.items())),
        "error_types": dict(sorted(errors.items())),
        "seconds": round(seconds, 3),
        "qps": round(len(ok) / seconds, 2) if seconds > 0 else 0.0,
        "latency_ms": latency,
        "server_ms": mean_stages([s.timings for s in ok if s.timings]),
    }


async def _one_request(
    client: httpx.AsyncClient, params: dict[str, Any]
) -> tuple[int | None, str | None, dict[str, float] | None]:
    try:
        response = await client.get("/api/search", params=params)
    except httpx.HTTPError as exc:
        return None, type(exc).__name__, None
    if response.status_code != 200:
        return response.status_code, None, None
    try:
        timings = response.json().get("timings_ms")
    except (ValueError, AttributeError):
        return response.status_code, "InvalidBody", None
    return response.status_code, None, timings if isinstance(timings, dict) else None


async def _run(
    client: httpx.AsyncClient,
    queries: Sequence[str],
    mode: str,
    concurrency: int,
    duration: float,
    warmup: float,
    k: int,
) -> list[Sample]:
    base, rerank = split_mode(mode)
    cursor = itertools.count()
    samples: list[Sample] = []
    measure_from = time.perf_counter() + warmup
    stop_at = measure_from + duration

    async def worker() -> None:
        while time.perf_counter() < stop_at:
            params: dict[str, Any] = {
                "q": queries[next(cursor) % len(queries)],
                "mode": base,
                "k": k,
            }
            if rerank:
                params["rerank"] = "true"
            started = time.perf_counter()
            status, error, timings = await _one_request(client, params)
            ended = time.perf_counter()
            if measure_from <= ended <= stop_at:
                samples.append(Sample(started, ended, status, error, timings))

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return samples


async def _server_info(client: httpx.AsyncClient, url: str) -> dict[str, Any]:
    try:
        response = await client.get("/api/health")
    except httpx.TransportError as exc:
        raise RuntimeError(f"cannot reach the search API at {url}: {exc}") from exc
    info: dict[str, Any] = {"status_code": response.status_code}
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        info.update(body)
    return info


async def _load(
    url: str,
    collection: Collection,
    queries: Sequence[str],
    modes: Sequence[str],
    concurrency: Sequence[int],
    *,
    duration: float,
    warmup: float,
    k: int,
    headers: dict[str, str],
    timeout: float,
    transport: httpx.AsyncBaseTransport | None,
    progress: Callable[[str], Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    runs: list[dict[str, Any]] = []
    limits = httpx.Limits(
        max_connections=max(concurrency), max_keepalive_connections=max(concurrency)
    )
    async with httpx.AsyncClient(
        base_url=url,
        headers=headers,
        limits=limits,
        timeout=timeout,
        transport=transport,
    ) as client:
        server = await _server_info(client, url)
        served = server.get("collection")
        if served and served != collection.name:
            progress(
                f"note: the server serves {served!r}; queries come from "
                f"{collection.name!r}"
            )
        for mode in modes:
            for workers in concurrency:
                samples = await _run(
                    client, queries, mode, workers, duration, warmup, k
                )
                summary = summarize(samples, duration)
                runs.append({"mode": mode, "concurrency": workers, **summary})
                lat = summary["latency_ms"]
                progress(
                    f"{mode} c={workers}: {summary['qps']:.1f} QPS  "
                    f"p50 {lat['p50']:.1f}  p95 {lat['p95']:.1f}  "
                    f"p99 {lat['p99']:.1f} ms  "
                    f"errors {summary['errors']}/{summary['count']}"
                )
    return server, runs


def run_load(
    url: str,
    collection: Collection,
    *,
    modes: Sequence[str],
    concurrency: Sequence[int],
    duration: float = 20.0,
    warmup: float = 2.0,
    k: int = 10,
    api_key: str | None = None,
    seed: int = 13,
    progress: Callable[[str], Any] = print,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: float = 60.0,
) -> dict:
    """Load-test ``GET {url}/api/search`` for every (mode, concurrency) pair,
    ``warmup + duration`` seconds each, with the collection's queries cycled in
    a seeded shuffled order. ``mode`` may end in ``+rerank``."""
    for mode in modes:
        split_mode(mode)  # fail before any traffic on a bad mode
    if not concurrency or min(concurrency) < 1:
        raise ValueError("concurrency values must be >= 1")
    queries = [
        text.strip()[:MAX_QUERY_CHARS]
        for _, text in load_queries(collection)
        if text.strip()
    ]
    if not queries:
        raise ValueError(f"{collection.name}: no queries to send")
    random.Random(seed).shuffle(queries)
    headers = {"X-API-Key": api_key} if api_key else {}
    params = {
        "modes": list(modes),
        "concurrency": list(concurrency),
        "duration": duration,
        "warmup": warmup,
        "k": k,
        "timeout": timeout,
        "queries": len(queries),
        "api_key": bool(api_key),
    }
    server, runs = asyncio.run(
        _load(
            url.rstrip("/"),
            collection,
            queries,
            modes,
            concurrency,
            duration=duration,
            warmup=warmup,
            k=k,
            headers=headers,
            timeout=timeout,
            transport=transport,
            progress=progress,
        )
    )
    return {
        "kind": "load",
        "url": url,
        "collection": collection.name,
        "server": server,
        "params": params,
        "runs": runs,
        "metadata": metadata(seed=seed, params=params),
    }
