"""JSON logs, Prometheus stage metrics and OpenTelemetry stage spans."""

from __future__ import annotations

import io
import json
import logging
import sys
from pathlib import Path

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode
from prometheus_client import REGISTRY

from semsearch import observability
from semsearch.observability import (
    JsonFormatter,
    Stages,
    configure_logging,
    configure_tracing,
)
from semsearch.search import SearchParams


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
def spans(monkeypatch):
    """Stage spans go to an in-memory exporter through a local provider (the
    global provider is left alone: it can only be set once per process)."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(
        trace, "get_tracer", lambda name, *a, **kw: provider.get_tracer(name, *a, **kw)
    )
    yield exporter, provider.get_tracer("tests")
    provider.shutdown()


# --- JSON logs ------------------------------------------------------------------ #


@pytest.fixture
def json_log():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("semsearch.tests.json")
    logger.handlers[:] = [handler]
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    def lines() -> list[dict]:
        return [json.loads(line) for line in stream.getvalue().splitlines()]

    yield logger, lines
    logger.handlers.clear()


def test_json_formatter_emits_one_json_object_per_line(json_log):
    logger, lines = json_log
    logger.info(
        "searched %s in %d ms",
        "espresso",
        12,
        extra={"route": "/api/search", "status": 200, "where": Path("/srv/x")},
    )
    logger.warning("second")
    first, second = lines()
    assert first["msg"] == "searched espresso in 12 ms"
    assert (first["level"], first["logger"]) == ("info", "semsearch.tests.json")
    assert first["route"] == "/api/search" and first["status"] == 200
    assert first["where"] == "/srv/x"  # not JSON-serialisable: stringified
    assert first["ts"].endswith("+00:00")
    assert "trace_id" not in first  # no active span
    # LogRecord internals are not copied into the entry
    assert not {"args", "levelno", "pathname", "msecs", "exc_info"} & set(first)
    assert second["level"] == "warning" and second["msg"] == "second"


def test_json_formatter_skips_private_extras(json_log):
    logger, lines = json_log
    logger.info("x", extra={"_internal": 1, "public": 2})
    (entry,) = lines()
    assert "_internal" not in entry and entry["public"] == 2


def test_json_formatter_includes_exceptions(json_log):
    logger, lines = json_log
    try:
        raise ValueError("boom")
    except ValueError:
        logger.exception("failed")
    (entry,) = lines()
    assert entry["level"] == "error"
    assert "Traceback" in entry["exc"] and "ValueError: boom" in entry["exc"]


def test_json_formatter_adds_the_trace_id_inside_a_span(json_log, spans):
    logger, lines = json_log
    _, tracer = spans
    with tracer.start_as_current_span("request") as span:
        logger.info("inside")
    (entry,) = lines()
    assert entry["trace_id"] == format(span.get_span_context().trace_id, "032x")
    assert len(entry["trace_id"]) == 32


def test_configure_logging(capsys):
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    try:
        configure_logging("warning", json_logs=True)
        assert root.level == logging.WARNING
        assert len(root.handlers) == 1
        assert isinstance(root.handlers[0].formatter, JsonFormatter)
        logging.getLogger("semsearch.tests.cfg").info("dropped")
        logging.getLogger("semsearch.tests.cfg").warning("kept", extra={"k": 1})
        (line,) = capsys.readouterr().err.splitlines()
        assert json.loads(line)["msg"] == "kept"

        configure_logging("debug", json_logs=False)
        logging.getLogger("semsearch.tests.cfg").debug("plain text")
        err = capsys.readouterr().err
        assert "DEBUG semsearch.tests.cfg: plain text" in err
    finally:
        root.handlers[:], level = saved
        root.setLevel(level)


# --- Stages: timings and Prometheus --------------------------------------------- #


def test_stage_records_timing_and_histogram():
    count = sample("semsearch_stage_seconds_count", stage="unit_ok")
    total = sample("semsearch_stage_seconds_sum", stage="unit_ok")
    top = sample("semsearch_stage_seconds_bucket", stage="unit_ok", le="10.0")
    stages = Stages()
    with stages.stage("unit_ok"):
        pass
    assert set(stages.timings_ms) == {"unit_ok"}
    assert isinstance(stages.timings_ms["unit_ok"], float)
    assert 0 <= stages.timings_ms["unit_ok"] < 1000
    assert sample("semsearch_stage_seconds_count", stage="unit_ok") == count + 1
    assert sample("semsearch_stage_seconds_sum", stage="unit_ok") >= total
    assert sample("semsearch_stage_seconds_bucket", stage="unit_ok", le="10.0") == (
        top + 1
    )


def test_stage_records_even_when_it_raises():
    count = sample("semsearch_stage_seconds_count", stage="unit_err")
    stages = Stages()
    with pytest.raises(RuntimeError), stages.stage("unit_err"):
        raise RuntimeError("stage failed")
    assert "unit_err" in stages.timings_ms
    assert sample("semsearch_stage_seconds_count", stage="unit_err") == count + 1


def test_search_observes_each_stage_and_counts_searches(engine):
    before = {
        s: sample("semsearch_stage_seconds_count", stage=s)
        for s in ("embed", "ann", "bm25", "fuse", "rerank")
    }
    searches = sample("semsearch_searches_total", mode="hybrid", rerank="true")
    engine.search("espresso", SearchParams(mode="hybrid", rerank=True))
    for stage, count in before.items():
        assert sample("semsearch_stage_seconds_count", stage=stage) == count + 1
    assert sample("semsearch_searches_total", mode="hybrid", rerank="true") == (
        searches + 1
    )


# --- Stages: OpenTelemetry spans ------------------------------------------------ #


def test_stage_opens_a_span(spans):
    exporter, _ = spans
    stages = Stages()
    with stages.stage("unit_span"):
        pass
    (span,) = exporter.get_finished_spans()
    assert span.name == "semsearch.unit_span"
    assert span.instrumentation_scope.name == observability.TRACER_NAME


def test_a_failing_stage_marks_its_span(spans):
    exporter, _ = spans
    with pytest.raises(KeyError), Stages().stage("unit_fail"):
        raise KeyError("missing")
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert any(event.name == "exception" for event in span.events)


def test_hybrid_search_spans_nest_under_the_request(engine, spans):
    exporter, tracer = spans
    with tracer.start_as_current_span("request") as request:
        engine.search("espresso coffee", SearchParams(mode="hybrid", rerank=True))
    finished = {s.name: s for s in exporter.get_finished_spans()}
    stage_names = {
        "semsearch.embed",
        "semsearch.ann",
        "semsearch.bm25",
        "semsearch.fuse",
        "semsearch.rerank",
    }
    assert set(finished) == stage_names | {"request"}
    root = request.get_span_context()
    for name in stage_names:
        span = finished[name]
        # bm25 runs on a worker thread and still joins the request's trace
        assert span.context.trace_id == root.trace_id, name
        assert span.parent is not None and span.parent.span_id == root.span_id, name


def test_search_spans_per_mode(engine, spans):
    exporter, _ = spans
    expected = {
        "bm25": {"semsearch.bm25"},
        "vector": {"semsearch.embed", "semsearch.ann"},
        "hybrid": {
            "semsearch.embed",
            "semsearch.ann",
            "semsearch.bm25",
            "semsearch.fuse",
        },
    }
    for mode, names in expected.items():
        exporter.clear()
        engine.search("espresso coffee", SearchParams(mode=mode))
        assert {s.name for s in exporter.get_finished_spans()} == names, mode


# --- configure_tracing ---------------------------------------------------------- #


def test_configure_tracing_none_installs_nothing():
    provider = trace.get_tracer_provider()
    assert configure_tracing("none") is None
    assert trace.get_tracer_provider() is provider


def test_configure_tracing_rejects_unknown_exporters():
    provider = trace.get_tracer_provider()
    with pytest.raises(ValueError, match="exporter"):
        configure_tracing("zipkin")
    assert trace.get_tracer_provider() is provider


def test_logs_go_to_stderr_by_default(capsys):
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    try:
        configure_logging()
        assert root.handlers[0].stream is sys.stderr
    finally:
        root.handlers[:], level = saved
        root.setLevel(level)
