"""Structured logs, Prometheus metrics and OpenTelemetry traces.

Every query stage (``embed`` → ``ann`` → ``bm25`` → ``fuse`` → ``rerank``) runs
inside ``Stages.stage(name)``, which does three things at once:

- records the stage's wall time in the response's ``timings_ms``;
- observes it in the ``semsearch_stage_seconds{stage=...}`` histogram;
- opens an OpenTelemetry span ``semsearch.<stage>`` under the request's span.

A router (``router.py``) also opens a ``semsearch.shard`` span for every call
to a shard and counts each call in ``semsearch_shard_requests_total``, labelled
by shard and outcome. A remote shard receives the trace context in a
``traceparent`` header, so its spans join the router's trace.

Tracing costs nothing until ``configure_tracing`` installs a provider: the
OpenTelemetry API hands out non-recording spans by default.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from opentelemetry import context as otel_context
from opentelemetry import trace
from prometheus_client import Counter, Gauge, Histogram

TRACER_NAME = "semsearch"

# Latency buckets from 0.5 ms to 10 s: the query stages are sub-millisecond to
# tens of milliseconds, a cold rerank or a huge page can take seconds.
_BUCKETS = (
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)

STAGE_SECONDS = Histogram(
    "semsearch_stage_seconds",
    "Time spent in each query stage.",
    ["stage"],
    buckets=_BUCKETS,
)
REQUESTS = Counter(
    "semsearch_http_requests_total",
    "HTTP requests by route, method and status code.",
    ["route", "method", "status"],
)
REQUEST_SECONDS = Histogram(
    "semsearch_http_request_seconds",
    "HTTP request latency by route.",
    ["route", "method"],
    buckets=_BUCKETS,
)
SEARCHES = Counter(
    "semsearch_searches_total",
    "Searches by mode and whether they were reranked.",
    ["mode", "rerank"],
)
RATE_LIMITED = Counter(
    "semsearch_rate_limited_total", "Requests rejected by the rate limiter."
)
INDEX_ROWS = Gauge(
    "semsearch_index_rows", "Rows in each index of the served collection.", ["index"]
)
# Sharded search. Shard names come from the shard map, so the label values are
# bounded by configuration, not by clients.
SHARD_REQUESTS = Counter(
    "semsearch_shard_requests_total",
    "Calls from the router to each shard, by operation and outcome.",
    ["shard", "op", "status"],
)
SHARD_SECONDS = Histogram(
    "semsearch_shard_request_seconds",
    "Time from the router's call to a shard's answer, or to giving up on it.",
    ["shard", "op"],
    buckets=_BUCKETS,
)
SHARDED_SEARCHES = Counter(
    "semsearch_sharded_searches_total",
    "Routed searches: complete (every shard answered), partial (enough shards "
    "answered) or failed (too few did).",
    ["outcome"],
)


class Stages:
    """Times, measures and traces the stages of one request."""

    def __init__(self) -> None:
        self.timings_ms: dict[str, float] = {}
        self._tracer = trace.get_tracer(TRACER_NAME)
        self.context = otel_context.get_current()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        # attach the request's trace context: a stage may run on a worker thread
        token = otel_context.attach(self.context)
        started = time.perf_counter()
        try:
            with self._tracer.start_as_current_span(f"semsearch.{name}"):
                yield
        finally:
            elapsed = time.perf_counter() - started
            otel_context.detach(token)
            self.timings_ms[name] = round(elapsed * 1000, 3)
            STAGE_SECONDS.labels(stage=name).observe(elapsed)


def configure_tracing(exporter: str = "none", service_name: str = "semsearch") -> None:
    """``exporter``: ``none`` (default), ``console``, or ``otlp`` (OTLP/HTTP to
    ``OTEL_EXPORTER_OTLP_ENDPOINT``; needs the ``otel`` extra)."""
    if exporter == "none":
        return
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        ConsoleSpanExporter,
        SpanExporter,
    )

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    span_exporter: SpanExporter
    if exporter == "console":
        span_exporter = ConsoleSpanExporter()
    elif exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        span_exporter = OTLPSpanExporter()
    else:
        raise ValueError(f"unknown trace exporter {exporter!r}")
    provider.add_span_processor(BatchSpanProcessor(span_exporter))
    trace.set_tracer_provider(provider)


_RESERVED = set(vars(logging.makeLogRecord({})))


class JsonFormatter(logging.Formatter):
    """One JSON object per line: easy to ship to Loki, CloudWatch or ELK."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        span = trace.get_current_span().get_span_context()
        if span.is_valid:
            entry["trace_id"] = format(span.trace_id, "032x")
        for key, value in vars(record).items():
            if key not in _RESERVED and not key.startswith("_"):
                entry[key] = value
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging(level: str = "info", json_logs: bool = True) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        JsonFormatter()
        if json_logs
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
