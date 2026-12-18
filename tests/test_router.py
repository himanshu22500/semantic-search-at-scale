"""Sharded search: the shard map, fan-out, the merge, timeouts and errors,
the minimum number of shards, and remote shards over (mocked) HTTP.

The tiny corpus is split by doc_id into two shard collections
(``shard_collections``); the unsplit collection (``engine``) is the reference.
"""

from __future__ import annotations

import json
import logging
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.trace import StatusCode
from prometheus_client import REGISTRY

from semsearch.config import Settings
from semsearch.embed import HashEmbedder
from semsearch.filters import Filters
from semsearch.rerank import OverlapReranker
from semsearch.router import (
    LocalShard,
    RemoteShard,
    ShardMap,
    ShardRouter,
    ShardsUnavailable,
    ShardWriteError,
    load_shard_map,
    open_router,
    sum_results,
)
from semsearch.search import SearchEngine, SearchParams
from semsearch.sharding import shard_for

QUERY = "espresso coffee pressure"
RERANK_QUERY = "espresso hot water flour yeast bacteria"
SHARD_NAMES = ["tiny-shard-0-of-2", "tiny-shard-1-of-2"]


def keys(hits):
    return [(h.doc_id, h.chunk_no) for h in hits]


def owner(doc_id: str) -> str:
    return SHARD_NAMES[shard_for(doc_id, 2)]


@pytest.fixture
def local_shards(shard_collections, embedder):
    return [
        LocalShard(c.name, SearchEngine(c, embedder), timeout_s=5.0)
        for c in shard_collections
    ]


@pytest.fixture
def router(local_shards):
    router = ShardRouter(local_shards, name="tiny", reranker=OverlapReranker())
    yield router
    router.close()


def search(router, query=QUERY, **params):
    return router.search(query, SearchParams(**params))


# --- the merge ------------------------------------------------------------------- #


@pytest.mark.parametrize("k", [3, 15])
def test_vector_search_over_shards_matches_one_collection(router, engine, k):
    # Cosine similarities are comparable across shards, so the merged list is
    # exactly the one collection's list.
    single = engine.search(QUERY, SearchParams(mode="vector", k=k)).hits
    sharded = search(router, mode="vector", k=k).hits
    assert keys(sharded) == keys(single)
    assert [h.score for h in sharded] == pytest.approx([h.score for h in single])
    assert [h.ranks for h in sharded] == [h.ranks for h in single]


def test_bm25_over_shards_finds_the_same_chunks(router, engine):
    # BM25 statistics are per shard, so scores differ on a corpus this small;
    # the chunks that match are the same.
    query = "word3 espresso water"
    single = engine.search(query, SearchParams(mode="bm25", k=20)).hits
    sharded = search(router, query, mode="bm25", k=20).hits
    assert sorted(keys(sharded)) == sorted(keys(single))
    scores = [h.score for h in sharded]
    assert scores == sorted(scores, reverse=True)


def test_hybrid_fuses_the_global_ranks_of_every_shard(router):
    result = search(router, mode="hybrid", k=15)
    hits = result.hits
    assert {h.shard for h in hits} == set(SHARD_NAMES)
    assert all(h.shard == owner(h.doc_id) for h in hits)
    for name in ("bm25", "vector"):
        ranks = sorted(h.ranks[name] for h in hits if name in h.ranks)
        assert ranks == list(range(1, len(ranks) + 1)), name
    for hit in hits:
        expected = sum(1 / (60 + rank) for rank in hit.ranks.values())
        assert hit.score == pytest.approx(expected)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert hits[0].doc_id == "d6"
    assert set(result.timings_ms) == {"fanout", "merge", "fuse", "total"}


def test_pages_are_slices_of_one_ranking(router):
    whole = search(router, k=12).hits
    pages = [search(router, k=4, offset=offset).hits for offset in (0, 4, 8)]
    assert keys([h for page in pages for h in page]) == keys(whole)
    assert len({(h.shard, h.chunk_id) for h in whole}) == 12
    assert search(router, k=5, offset=100).hits == []


def test_group_by_doc_keeps_one_chunk_per_document(router):
    query = "word3 word20 word33 espresso"
    ungrouped = [h.doc_id for h in search(router, query, mode="vector", k=20).hits]
    assert ungrouped.count("d12") > 1
    grouped = [
        h.doc_id
        for h in search(router, query, mode="vector", k=20, group_by_doc=True).hits
    ]
    assert len(grouped) == len(set(grouped)) == len(set(ungrouped))
    first = search(router, query, mode="vector", k=3, group_by_doc=True).hits
    second = search(router, query, mode="vector", k=3, offset=3, group_by_doc=True)
    assert [h.doc_id for h in first + second.hits] == grouped[:6]


def test_rerank_runs_once_on_the_merged_list(router):
    result = search(router, RERANK_QUERY, rerank=True, rerank_depth=5, k=10)
    hits = result.hits
    assert 0 < len(hits) <= 5
    assert "rerank" in result.timings_ms
    assert [h.ranks["rerank"] for h in hits] == list(range(1, len(hits) + 1))
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert hits[0].doc_id == "d5"  # the reranker's pick, not the retrievers'


def test_without_a_reranker_rerank_is_skipped(local_shards):
    router = ShardRouter(local_shards)
    try:
        result = search(router, rerank=True)
        assert "rerank" not in result.timings_ms
    finally:
        router.close()


def test_filters_reach_every_shard(router):
    food = search(router, filters=Filters(source=["food"]), k=20).hits
    assert food and {h.source for h in food} == {"food"}
    assert {h.shard for h in food} == set(SHARD_NAMES)  # d5 and d6 live apart
    by_id = search(router, filters=Filters(doc_id=["d1", "d12"]), mode="vector")
    assert {h.doc_id for h in by_id.hits} == {"d1", "d12"}


def test_responses_report_every_shard(router):
    result = search(router, mode="hybrid")
    assert result.partial is False
    assert [c.shard for c in result.shards] == SHARD_NAMES
    for call in result.shards:
        assert call.status == "ok" and call.error is None
        assert call.ms >= 0
        assert set(call.value.timings_ms) == {"embed", "ann", "bm25", "total"}
    body = result.to_dict()
    assert set(body) == {"hits", "timings_ms", "partial", "shards"}
    assert set(body["shards"][0]) == {"name", "status", "ms", "timings_ms"}
    assert body["hits"][0]["shard"] == owner(body["hits"][0]["doc_id"])


def test_a_bad_mode_raises(router):
    with pytest.raises(ValueError, match="mode"):
        search(router, mode="semantic")


# --- timeouts, errors and the minimum number of shards ---------------------------- #


def slow(shard: LocalShard, seconds: float, monkeypatch) -> None:
    retrieve = shard.engine.retrieve

    def slowly(*args, **kwargs):
        time.sleep(seconds)
        return retrieve(*args, **kwargs)

    monkeypatch.setattr(shard.engine, "retrieve", slowly)


def broken(shard: LocalShard, monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise RuntimeError("index files missing")

    monkeypatch.setattr(shard.engine, "retrieve", fail)


def test_a_slow_shard_times_out_and_the_result_is_partial(local_shards, monkeypatch):
    local_shards[0].timeout_s = 0.05
    slow(local_shards[0], 0.5, monkeypatch)
    router = ShardRouter(local_shards, min_shards=1)
    try:
        started = time.perf_counter()
        result = search(router, k=20)
        assert time.perf_counter() - started < 0.4  # didn't wait for the shard
    finally:
        router.close()
    assert result.partial is True
    timed_out, answered = result.shards
    assert (timed_out.status, timed_out.error) == ("timeout", "no answer within 0.05s")
    assert timed_out.ms >= 50
    assert answered.status == "ok"
    assert result.hits and {h.shard for h in result.hits} == {SHARD_NAMES[1]}
    assert result.to_dict()["shards"][0] == {
        "name": SHARD_NAMES[0],
        "status": "timeout",
        "ms": timed_out.ms,
        "error": "no answer within 0.05s",
    }


def test_a_failing_shard_is_reported_with_its_error(local_shards, monkeypatch):
    broken(local_shards[1], monkeypatch)
    router = ShardRouter(local_shards, min_shards=1)
    try:
        result = search(router)
    finally:
        router.close()
    assert result.partial is True
    assert [c.status for c in result.shards] == ["ok", "error"]
    assert result.shards[1].error == "index files missing"
    assert {h.shard for h in result.hits} == {SHARD_NAMES[0]}


def test_too_few_shards_fail_the_search(local_shards, monkeypatch):
    broken(local_shards[1], monkeypatch)
    router = ShardRouter(local_shards)  # min_shards defaults to all of them
    try:
        with pytest.raises(ShardsUnavailable) as caught:
            search(router)
    finally:
        router.close()
    error = caught.value
    assert str(error) == "1 of 2 shards answered; at least 2 must answer"
    assert error.required == 2
    assert [c.status for c in error.calls] == ["ok", "error"]
    body = error.to_dict()
    assert body["message"] == str(error)
    assert [s["status"] for s in body["shards"]] == ["ok", "error"]


def test_no_shard_answering_fails_even_with_min_shards_one(local_shards, monkeypatch):
    for shard in local_shards:
        broken(shard, monkeypatch)
    router = ShardRouter(local_shards, min_shards=1)
    try:
        with pytest.raises(ShardsUnavailable, match="0 of 2 shards answered"):
            search(router)
    finally:
        router.close()


def test_router_arguments_are_checked(local_shards):
    with pytest.raises(ValueError, match="at least one shard"):
        ShardRouter([])
    with pytest.raises(ValueError, match="min_shards"):
        ShardRouter(local_shards, min_shards=3)


# --- metrics and spans ------------------------------------------------------------- #


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def shard_counts(op: str = "search") -> dict[tuple[str, str], float]:
    return {
        (shard, status): sample(
            "semsearch_shard_requests_total", shard=shard, op=op, status=status
        )
        for shard in SHARD_NAMES
        for status in ("ok", "timeout", "error")
    }


def test_metrics_count_each_shard_call_by_outcome(local_shards, monkeypatch):
    outcomes = ("complete", "partial", "failed")
    searches = {
        o: sample("semsearch_sharded_searches_total", outcome=o) for o in outcomes
    }
    before = shard_counts()
    latency = sample(
        "semsearch_shard_request_seconds_count", shard=SHARD_NAMES[0], op="search"
    )
    router = ShardRouter(local_shards, min_shards=1)
    try:
        search(router)  # complete
        local_shards[0].timeout_s = 0.05
        slow(local_shards[0], 0.3, monkeypatch)
        search(router)  # partial: shard 0 timed out
        broken(local_shards[1], monkeypatch)
        with pytest.raises(ShardsUnavailable):
            search(router)  # failed: shard 0 timed out, shard 1 failed
    finally:
        router.close()
    after = shard_counts()
    delta = {
        key: after[key] - before[key] for key in after if after[key] != before[key]
    }
    assert delta == {
        (SHARD_NAMES[0], "ok"): 1,
        (SHARD_NAMES[0], "timeout"): 2,
        (SHARD_NAMES[1], "ok"): 2,
        (SHARD_NAMES[1], "error"): 1,
    }
    for outcome in outcomes:
        assert sample("semsearch_sharded_searches_total", outcome=outcome) == (
            searches[outcome] + 1
        )
    assert (
        sample(
            "semsearch_shard_request_seconds_count", shard=SHARD_NAMES[0], op="search"
        )
        == latency + 3
    )


def test_one_span_per_shard_call_under_the_fanout_stage(
    local_shards, spans, monkeypatch
):
    exporter, tracer = spans
    broken(local_shards[1], monkeypatch)
    router = ShardRouter(local_shards, min_shards=1)
    try:
        with tracer.start_as_current_span("request") as request:
            search(router, mode="hybrid")
    finally:
        router.close()
    finished = exporter.get_finished_spans()
    by_name: dict[str, list] = {}
    for span in finished:
        by_name.setdefault(span.name, []).append(span)
    (fanout,) = by_name["semsearch.fanout"]
    shard_spans = {
        s.attributes["semsearch.shard"]: s for s in by_name["semsearch.shard"]
    }
    assert set(shard_spans) == set(SHARD_NAMES)
    trace_id = request.get_span_context().trace_id
    for span in shard_spans.values():
        assert span.context.trace_id == trace_id
        assert span.parent.span_id == fanout.context.span_id
        assert span.attributes["semsearch.shard.kind"] == "local"
        assert span.attributes["semsearch.shard.op"] == "search"
    ok, failed = shard_spans[SHARD_NAMES[0]], shard_spans[SHARD_NAMES[1]]
    assert ok.attributes["semsearch.shard.status"] == "ok"
    assert ok.status.status_code != StatusCode.ERROR
    assert failed.attributes["semsearch.shard.status"] == "error"
    assert failed.status.status_code == StatusCode.ERROR
    assert failed.status.description == "index files missing"
    assert any(event.name == "exception" for event in failed.events)
    # the answering shard's own stages nest under its shard span
    for stage in ("semsearch.embed", "semsearch.ann", "semsearch.bm25"):
        (span,) = by_name[stage]
        assert span.parent.span_id == ok.context.span_id, stage
    assert {"semsearch.merge", "semsearch.fuse"} <= set(by_name)


def test_a_timed_out_shard_span_ends_when_the_router_gives_up(
    local_shards, spans, monkeypatch
):
    exporter, _ = spans
    local_shards[0].timeout_s = 0.05
    slow(local_shards[0], 0.3, monkeypatch)
    router = ShardRouter(local_shards, min_shards=1)
    try:
        search(router, mode="bm25")
        shard_spans = {
            s.attributes["semsearch.shard"]: s
            for s in exporter.get_finished_spans()
            if s.name == "semsearch.shard"
        }
    finally:
        router.close()
    span = shard_spans[SHARD_NAMES[0]]
    assert span.attributes["semsearch.shard.status"] == "timeout"
    assert span.status.description == "no answer within 0.05s"
    assert (span.end_time - span.start_time) / 1e9 < 0.25


# --- remote shards over HTTP ----------------------------------------------------- #


class FakeShards:
    """Remote shards behind ``httpx.MockTransport``: ``ok.test`` answers from
    a real engine; the others time out, fail or are unreachable."""

    def __init__(self, engine: SearchEngine) -> None:
        self.engine = engine
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host = request.url.host
        if host == "slow.test":
            raise httpx.ReadTimeout("read timed out", request=request)
        if host == "down.test":
            raise httpx.ConnectError("connection refused", request=request)
        if host == "busy.test":
            return httpx.Response(
                503, json={"detail": "the search engine is not loaded"}
            )
        body = json.loads(request.content)
        params = SearchParams(
            mode=body["mode"],
            nprobes=body["nprobes"],
            filters=Filters(
                source=body.get("source", []),
                doc_id=body.get("doc_id", []),
                min_words=body.get("min_words"),
                max_words=body.get("max_words"),
            ),
        )
        retrieval = self.engine.retrieve(body["q"], params, depth=body["depth"])
        return httpx.Response(200, json=retrieval.to_dict())


@pytest.fixture
def fake(shard_collections, embedder):
    engine = SearchEngine(shard_collections[1], embedder)
    yield FakeShards(engine)
    engine.close()


def remote(name: str, host: str, fake: FakeShards, **kwargs) -> RemoteShard:
    return RemoteShard(
        name, f"http://{host}", transport=httpx.MockTransport(fake), **kwargs
    )


def test_remote_shard_results_merge_like_local_ones(local_shards, router, fake):
    mixed = ShardRouter(
        [local_shards[0], remote(SHARD_NAMES[1], "ok.test", fake, api_key="k1")]
    )
    try:
        for mode in ("bm25", "vector", "hybrid"):
            got = search(mixed, mode=mode, k=15)
            want = search(router, mode=mode, k=15)
            assert keys(got.hits) == keys(want.hits), mode
            assert [h.shard for h in got.hits] == [h.shard for h in want.hits]
            assert [h.score for h in got.hits] == pytest.approx(
                [h.score for h in want.hits]
            )
        assert set(got.shards[1].value.timings_ms) >= {"bm25", "ann", "total"}
    finally:
        mixed.close()


def test_remote_shard_requests_carry_the_query_filters_and_key(fake):
    shard = remote("s1", "ok.test", fake, api_key="shard-key")
    params = SearchParams(
        mode="hybrid", nprobes=33, filters=Filters(source=["food"], min_words=3)
    )
    retrieval = shard.retrieve(QUERY, params, depth=7)
    shard.close()
    (request,) = fake.requests
    assert (request.method, request.url.path) == ("POST", "/api/retrieve")
    assert request.headers["X-API-Key"] == "shard-key"
    assert json.loads(request.content) == {
        "q": QUERY,
        "mode": "hybrid",
        "depth": 7,
        "nprobes": 33,
        "source": ["food"],
        "min_words": 3,
    }
    hits = [h for hits in retrieval.lists.values() for h in hits]
    assert hits and {h.shard for h in hits} == {"s1"}
    assert {h.source for h in hits} == {"food"}


def test_remote_shards_get_the_trace_context(fake, spans):
    exporter, tracer = spans
    router = ShardRouter([remote("s1", "ok.test", fake)])
    try:
        with tracer.start_as_current_span("request"):
            search(router, mode="bm25")
    finally:
        router.close()
    (span,) = [s for s in exporter.get_finished_spans() if s.name == "semsearch.shard"]
    (request,) = fake.requests
    version, trace_id, span_id, _ = request.headers["traceparent"].split("-")
    assert (version, int(trace_id, 16), int(span_id, 16)) == (
        "00",
        span.context.trace_id,
        span.context.span_id,
    )
    assert span.attributes["semsearch.shard.kind"] == "remote"


@pytest.mark.parametrize(
    ("host", "status", "error"),
    [
        ("slow.test", "timeout", "read timed out"),
        ("down.test", "error", "connection refused"),
        ("busy.test", "error", "HTTP 503: the search engine is not loaded"),
    ],
)
def test_remote_shard_failures(local_shards, fake, host, status, error):
    router = ShardRouter(
        [local_shards[0], remote("s1", host, fake, timeout_s=1.0)], min_shards=1
    )
    try:
        result = search(router)
    finally:
        router.close()
    assert result.partial is True
    assert (result.shards[1].status, result.shards[1].error) == (status, error)
    assert result.hits and {h.shard for h in result.hits} == {SHARD_NAMES[0]}


def test_a_remote_shard_without_an_answer_times_out(local_shards, monkeypatch):
    def hang(request):
        time.sleep(0.5)
        return httpx.Response(500)

    shard = RemoteShard(
        "s1", "http://hang.test", timeout_s=0.05, transport=httpx.MockTransport(hang)
    )
    router = ShardRouter([local_shards[0], shard], min_shards=1)
    try:
        result = search(router)
    finally:
        router.close()
    assert (result.shards[1].status, result.shards[1].error) == (
        "timeout",
        "no answer within 0.05s",
    )


@pytest.fixture
def _restore_logging():
    """create_app() installs its own root log handler; put pytest's back."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


def test_a_real_shard_server_answers_the_router(
    shard_collections, embedder, router, _restore_logging
):
    """End to end over HTTP: shard 1 is a `semsearch serve` app with an API key."""
    from semsearch.api import create_app

    engine = SearchEngine(shard_collections[1], embedder)
    settings = Settings(_env_file=None, api_keys=["shard-key"], rate_limit_rps=0)
    with TestClient(create_app(engine, settings)) as client:
        client.headers["X-API-Key"] = "shard-key"
        served = RemoteShard(SHARD_NAMES[1], "http://testserver", client=client)
        mixed = ShardRouter(
            [LocalShard(SHARD_NAMES[0], router.shards[0].engine), served]
        )
        result = search(mixed, k=15)
        assert [c.status for c in result.shards] == ["ok", "ok"]
        assert keys(result.hits) == keys(search(router, k=15).hits)
        client.headers["X-API-Key"] = "wrong"
        refused = ShardRouter([served], min_shards=1)
        with pytest.raises(ShardsUnavailable) as caught:
            search(refused)
        assert caught.value.calls[0].error == "HTTP 401: invalid API key"
    engine.close()


# --- writes go to the shard that owns the document --------------------------------- #

NEW_DOCS = [
    {"doc_id": f"n{i}", "title": f"Note {i}", "text": f"quokka marsupial note {i}"}
    for i in range(6)
]


def stored_ids(shard: LocalShard) -> set[str]:
    rows = shard.engine.vector.table.to_arrow().column("doc_id").to_pylist()
    return set(rows)


def test_upserts_land_on_the_owning_shard(router):
    owners = {d["doc_id"]: owner(d["doc_id"]) for d in NEW_DOCS}
    assert set(owners.values()) == set(SHARD_NAMES)  # both shards get some
    result = router.upsert(NEW_DOCS)
    assert result["upserted"] == 6 and result["chunks_added"] == 6
    assert set(result["shards"]) == set(SHARD_NAMES)
    for name, part in result["shards"].items():
        assert part["upserted"] == sum(1 for o in owners.values() if o == name)
    for shard in router.shards:
        mine = {d for d, o in owners.items() if o == shard.name}
        assert stored_ids(shard) & set(owners) == mine
    # searchable at once, from the owning shard
    hits = search(router, "quokka marsupial", mode="bm25", k=10).hits
    assert {h.doc_id for h in hits} == set(owners)
    assert all(h.shard == owners[h.doc_id] for h in hits)
    again = router.upsert(NEW_DOCS)
    assert (again["upserted"], again["unchanged"]) == (0, 6)


def test_an_upsert_touches_only_the_shards_it_needs(router):
    doc = NEW_DOCS[0]
    result = router.upsert([doc])
    assert list(result["shards"]) == [owner(doc["doc_id"])]
    assert router.owner(doc["doc_id"]).name == owner(doc["doc_id"])


def test_an_edited_document_is_replaced_on_its_shard(router):
    router.upsert([{"doc_id": "d6", "text": "Espresso, now about tea leaves."}])
    (hit,) = search(
        router, "tea leaves", mode="bm25", filters=Filters(doc_id=["d6"])
    ).hits
    assert hit.shard == owner("d6") and "tea" in hit.text
    assert search(router, "finely ground", mode="bm25").hits == []


def test_deletes_go_to_the_owning_shard(router):
    router.upsert(NEW_DOCS)
    result = router.delete(["n0", "d6", "d3", "no-such-doc", "n0", " "])
    assert (result["deleted_docs"], result["missing_docs"]) == (3, 1)
    owners = {d: owner(d) for d in ("n0", "d6", "d3", "no-such-doc")}
    assert set(result["shards"]) == set(owners.values())
    for name, part in result["shards"].items():
        assert part["deleted_docs"] + part["missing_docs"] == sum(
            1 for o in owners.values() if o == name
        )
    found = {h.doc_id for h in search(router, "espresso quokka note", k=50).hits}
    assert not found & {"n0", "d6", "d3"}
    assert "n1" in found


def test_an_upsert_needs_doc_ids(router):
    with pytest.raises(ValueError, match="doc_id"):
        router.upsert([{"doc_id": " ", "text": "x"}])


def test_a_failed_shard_write_is_reported(local_shards, monkeypatch):
    def fail(docs):
        raise RuntimeError("disk full")

    failing = local_shards[shard_for("n0", 2)]
    monkeypatch.setattr(failing, "upsert", fail)
    router = ShardRouter(local_shards)
    before = sample(
        "semsearch_shard_requests_total",
        shard=failing.name,
        op="upsert",
        status="error",
    )
    try:
        with pytest.raises(ShardWriteError) as caught:
            router.upsert(NEW_DOCS)
    finally:
        router.close()
    error = caught.value
    assert str(error) == (
        "upsert failed on 1 of 2 shards; the shards that answered ok applied "
        "their part, and retrying the whole request is safe"
    )
    statuses = {c.shard: (c.status, c.error) for c in error.calls}
    assert statuses[failing.name] == ("error", "disk full")
    body = error.to_dict()
    ok = [s for s in body["shards"] if s["status"] == "ok"]
    assert len(ok) == 1 and ok[0]["result"]["upserted"] > 0
    assert (
        sample(
            "semsearch_shard_requests_total",
            shard=failing.name,
            op="upsert",
            status="error",
        )
        == before + 1
    )


def test_a_write_that_fails_everywhere_says_so(local_shards, monkeypatch):
    def fail(doc_ids):
        raise RuntimeError("read-only file system")

    for shard in local_shards:
        monkeypatch.setattr(shard, "delete", fail)
    router = ShardRouter(local_shards)
    try:
        with pytest.raises(ShardWriteError, match="no shard applied its part"):
            router.delete(["d1", "d3"])
    finally:
        router.close()


def test_remote_writes_carry_only_the_owned_documents():
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(
            (request.url.host, request.url.path, request.headers["X-API-Key"], body)
        )
        if request.url.path == "/api/documents":
            return httpx.Response(
                200, json={"upserted": len(body["documents"]), "seconds": 0.5}
            )
        return httpx.Response(
            200, json={"deleted_docs": len(body["doc_ids"]), "seconds": 0.25}
        )

    shards = [
        RemoteShard(
            f"s{i}",
            f"http://s{i}.test",
            api_key=f"admin-{i}",
            transport=httpx.MockTransport(handler),
        )
        for i in range(2)
    ]
    router = ShardRouter(shards)
    try:
        docs = [d | {"lang": "en"} for d in NEW_DOCS]  # extra keys are not sent
        result = router.upsert(docs)
        deleted = router.delete(["n0", "n1", "n2"])
    finally:
        router.close()
    assert result["upserted"] == 6 and result["seconds"] == 0.5
    assert deleted["deleted_docs"] == 3
    for host, path, key, body in seen:
        index = int(host[1])
        assert key == f"admin-{index}"
        if path == "/api/documents":
            assert all(shard_for(d["doc_id"], 2) == index for d in body["documents"])
            assert all(set(d) == {"doc_id", "title", "text"} for d in body["documents"])
        else:
            assert path == "/api/documents/delete"
            assert all(shard_for(d, 2) == index for d in body["doc_ids"])


def test_remote_writes_are_batched(monkeypatch):
    monkeypatch.setattr("semsearch.router.REMOTE_WRITE_BATCH", 2)
    sizes = []

    def handler(request):
        sizes.append(len(json.loads(request.content)["doc_ids"]))
        return httpx.Response(200, json={"deleted_docs": sizes[-1], "missing_docs": 0})

    shard = RemoteShard("s0", "http://s0.test", transport=httpx.MockTransport(handler))
    assert shard.delete(["a", "b", "c", "d", "e"]) == {
        "deleted_docs": 5,
        "missing_docs": 0,
    }
    assert sizes == [2, 2, 1]
    shard.close()


def test_sum_results():
    assert sum_results(
        [{"upserted": 2, "seconds": 0.5, "ok": True}, {"upserted": 1, "seconds": 0.7}]
    ) == {"upserted": 3, "seconds": 0.7}
    assert sum_results([]) == {}


# --- the shard map ------------------------------------------------------------------ #


SHARD_MAP = """
name = "tiny-sharded"
min_shards = 1
timeout_s = 1.5

[[shards]]
collection = "tiny-shard-0-of-2"

[[shards]]
name = "far"
url = "http://far.test:8000/"
api_key_env = "TEST_SHARD_KEY"
timeout_s = 0.5
"""


def test_load_a_shard_map_file(tmp_path):
    path = tmp_path / "tiny.toml"
    path.write_text(SHARD_MAP)
    shard_map = load_shard_map(path)
    assert shard_map.name == "tiny-sharded"
    assert (shard_map.min_shards, shard_map.required) == (1, 1)
    assert (shard_map.timeout_s, shard_map.write_timeout_s) == (1.5, 60.0)
    local, far = shard_map.shards
    assert (local.name, local.collection, local.url) == (
        "tiny-shard-0-of-2",
        "tiny-shard-0-of-2",
        None,
    )
    assert (far.name, far.url, far.api_key_env, far.timeout_s) == (
        "far",
        "http://far.test:8000/",
        "TEST_SHARD_KEY",
        0.5,
    )


def test_shard_map_defaults(tmp_path):
    path = tmp_path / "corpus.toml"
    path.write_text(
        '[[shards]]\nurl = "http://a.test"\n[[shards]]\nurl = "http://b.test"'
    )
    shard_map = load_shard_map(str(path))
    assert shard_map.name == "corpus"  # the file name
    assert [s.name for s in shard_map.shards] == ["shard-0", "shard-1"]
    assert (shard_map.min_shards, shard_map.required) == (None, 2)
    assert shard_map.timeout_s == 2.0


def test_inline_shard_map():
    shard_map = load_shard_map(" tiny-shard-0-of-2, http://b.test:8000 ")
    assert shard_map.name == "shards"
    assert [(s.collection, s.url) for s in shard_map.shards] == [
        ("tiny-shard-0-of-2", None),
        (None, "http://b.test:8000"),
    ]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"shards": []}, "at least 1"),
        ({"shards": [{}]}, "exactly one of"),
        ({"shards": [{"collection": "a", "url": "http://a"}]}, "exactly one of"),
        ({"shards": [{"url": "ftp://a"}]}, "http"),
        ({"shards": [{"collection": "a", "api_key_env": "K"}]}, "remote shards"),
        ({"shards": [{"collection": "a"}, {"collection": "a"}]}, "unique: a"),
        ({"shards": [{"collection": "a"}], "min_shards": 2}, "only 1 shards"),
        ({"shards": [{"collection": "a"}], "timeout_s": 0}, "greater than 0"),
        ({"shards": [{"collection": "a"}], "replicas": 2}, "Extra inputs"),
    ],
)
def test_shard_map_validation(data, message):
    with pytest.raises(ValueError, match=message):
        ShardMap.model_validate(data)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("ftp://x", "invalid shard map: shards.0: shard url 'ftp://x' must start with"),
        (" , ", "invalid shard map: shards: .*at least 1 item"),
        ("a,a", "invalid shard map: shard names must be unique: a$"),
    ],
)
def test_a_bad_shard_map_is_one_short_line(spec, message):
    with pytest.raises(ValueError, match=message) as raised:
        load_shard_map(spec)
    assert type(raised.value) is ValueError
    assert "\n" not in str(raised.value)
    assert "pydantic" not in str(raised.value)


def test_a_missing_shard_map_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_shard_map(tmp_path / "missing.toml")


def settings_for(data_dir) -> Settings:
    return Settings(_env_file=None, data_dir=data_dir, rerank_backend="overlap")


def test_open_router_from_a_shard_map(shard_collections, data_dir):
    shard_map = ShardMap.model_validate(
        {
            "name": "tiny",
            "timeout_s": 1.5,
            "shards": [
                {"collection": "tiny-shard-0-of-2"},
                {"collection": "tiny-shard-1-of-2", "timeout_s": 0.25},
            ],
        }
    )
    router = open_router(shard_map, settings=settings_for(data_dir), rerank=True)
    try:
        local0, local1 = router.shards
        assert (router.name, router.min_shards) == ("tiny", 2)
        assert isinstance(router.reranker, OverlapReranker)
        assert (local0.timeout_s, local1.timeout_s) == (1.5, 0.25)
        # local shards share one query embedder
        assert isinstance(local0.engine.embedder, HashEmbedder)
        assert local0.engine.embedder is local1.engine.embedder
        assert router.vectors is True
        assert [c.status for c in search(router).shards] == ["ok", "ok"]
        assert router.info() == {
            "name": "tiny",
            "min_shards": 2,
            "shards": [
                {
                    "name": "tiny-shard-0-of-2",
                    "kind": "local",
                    "collection": "tiny-shard-0-of-2",
                    "timeout_s": 1.5,
                },
                {
                    "name": "tiny-shard-1-of-2",
                    "kind": "local",
                    "collection": "tiny-shard-1-of-2",
                    "timeout_s": 0.25,
                },
            ],
        }
    finally:
        router.close()


def test_open_router_gives_remote_shards_their_keys(data_dir, monkeypatch):
    monkeypatch.setenv("TEST_SHARD_KEY", "secret")
    shard_map = ShardMap.model_validate(
        {
            "write_timeout_s": 9,
            "shards": [
                {"url": "http://far.test/", "api_key_env": "TEST_SHARD_KEY"},
                {"url": "http://open.test", "timeout_s": 0.5},
            ],
        }
    )
    seen = []

    def handler(request):
        seen.append((request.url.host, request.headers.get("X-API-Key")))
        return httpx.Response(200, json={"lists": {"bm25": []}, "timings_ms": {}})

    router = open_router(
        shard_map,
        settings=settings_for(data_dir),
        transport=httpx.MockTransport(handler),
    )
    try:
        far, open_ = router.shards
        assert (far.url, far.timeout_s, far.write_timeout_s) == (
            "http://far.test",
            2.0,
            9,
        )
        assert open_.timeout_s == 0.5
        result = search(router, mode="bm25")
        assert [c.status for c in result.shards] == ["ok", "ok"]
        assert sorted(seen) == [("far.test", "secret"), ("open.test", None)]
        assert router.info()["shards"][1] == {
            "name": "shard-1",
            "kind": "remote",
            "url": "http://open.test",
            "timeout_s": 0.5,
        }
    finally:
        router.close()


def test_open_router_bm25_only_loads_no_embedder(shard_collections, data_dir):
    shard_map = load_shard_map(",".join(SHARD_NAMES))
    router = open_router(shard_map, settings=settings_for(data_dir), with_vectors=False)
    try:
        assert all(shard.engine.embedder is None for shard in router.shards)
        assert router.vectors is False and router.reranker is None
        assert search(router, mode="bm25").hits
    finally:
        router.close()


def test_open_router_refuses_shards_listed_out_of_order(shard_collections, data_dir):
    shard_map = load_shard_map(",".join(reversed(SHARD_NAMES)))
    with pytest.raises(ValueError, match="built as shard 1/2"):
        open_router(shard_map, settings=settings_for(data_dir))


def test_open_router_needs_the_api_key_variable(data_dir, monkeypatch):
    monkeypatch.delenv("TEST_SHARD_KEY", raising=False)
    shard_map = ShardMap.model_validate(
        {"shards": [{"url": "http://far.test", "api_key_env": "TEST_SHARD_KEY"}]}
    )
    with pytest.raises(ValueError, match="TEST_SHARD_KEY"):
        open_router(shard_map, settings=settings_for(data_dir))
