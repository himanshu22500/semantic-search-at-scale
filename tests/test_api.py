"""The HTTP API over the tiny indexed corpus (hash embedder, overlap reranker).

Auth, rate limits, CORS and body limits are in ``test_security.py``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import time

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from semsearch.config import Settings
from semsearch.hits import Hit
from semsearch.search import SearchEngine

pytest.importorskip("semsearch.updates")  # api.py imports it at module level

from semsearch.api import create_app  # noqa: E402

QUERY = "espresso coffee pressure"
HIT_KEYS = set(Hit(chunk_id=0, doc_id="").to_dict())
ADMIN = {"X-API-Key": "admin-key"}


def make_settings(**overrides) -> Settings:
    """Settings from code only: no .env file, auth and rate limit off."""
    overrides.setdefault("api_keys", [])
    overrides.setdefault("admin_api_keys", [])
    overrides.setdefault("rate_limit_rps", 0)
    return Settings(_env_file=None, **overrides)


@pytest.fixture(autouse=True)
def _restore_logging():
    """create_app() installs its own root log handler; put pytest's back."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine, make_settings())) as client:
        yield client


@pytest.fixture
def plain_engine(indexed, embedder):
    """An engine built without a reranker."""
    engine = SearchEngine(indexed, embedder)
    yield engine
    engine.close()


@pytest.fixture
def fake_updates(monkeypatch, engine):
    """Stand-ins for semsearch.updates and SearchEngine.refresh."""
    calls = []

    def upsert(collection, documents, embedder):
        calls.append(("upsert", collection, documents, embedder))
        return {"upserted": len(documents)}

    def delete(collection, doc_ids):
        calls.append(("delete", collection, doc_ids))
        return {"deleted": len(doc_ids)}

    monkeypatch.setattr("semsearch.api.upsert_documents", upsert)
    monkeypatch.setattr("semsearch.api.delete_documents", delete)
    monkeypatch.setattr(
        engine, "refresh", lambda: calls.append(("refresh",)), raising=False
    )
    return calls


def _search(client, **params):
    response = client.get("/api/search", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _sample(name: str, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


# --- search -------------------------------------------------------------------


def test_get_search_returns_hits_and_timings(client):
    body = _search(client, q=QUERY, k=3)
    assert set(body) == {
        "query",
        "mode",
        "k",
        "offset",
        "next_offset",
        "rerank",
        "collection",
        "hits",
        "timings_ms",
    }
    assert body["query"] == QUERY
    assert (body["mode"], body["k"], body["rerank"]) == ("hybrid", 3, False)
    assert body["collection"] == "tiny"
    assert len(body["hits"]) == 3
    assert set(body["hits"][0]) == HIT_KEYS
    assert body["hits"][0]["doc_id"] == "d6"
    assert set(body["hits"][0]["ranks"]) == {"bm25", "vector"}
    timings = body["timings_ms"]
    assert {"embed", "ann", "bm25", "fuse", "total"} <= set(timings)
    assert all(isinstance(ms, float) and ms >= 0 for ms in timings.values())


def test_post_search_takes_the_same_fields(client):
    response = client.post("/api/search", json={"q": QUERY, "k": 3, "mode": "bm25"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "bm25"
    assert body["hits"][0]["doc_id"] == "d6"
    get = _search(client, q=QUERY, k=3, mode="bm25")
    assert [h["chunk_id"] for h in body["hits"]] == [h["chunk_id"] for h in get["hits"]]


@pytest.mark.parametrize(
    ("mode", "stages"),
    [("bm25", {"bm25"}), ("vector", {"vector"}), ("hybrid", {"bm25", "vector"})],
)
def test_each_mode(client, mode, stages):
    body = _search(client, q=QUERY, mode=mode, k=5)
    assert body["mode"] == mode
    assert "d6" in [h["doc_id"] for h in body["hits"][:3]]
    for hit in body["hits"]:
        assert set(hit["ranks"]) <= stages


def test_rerank_adds_a_stage(client):
    body = _search(client, q=QUERY, rerank="true", k=3)
    assert body["rerank"] is True
    assert body["hits"][0]["doc_id"] == "d6"
    assert "rerank" in body["hits"][0]["ranks"]
    assert "rerank" in body["timings_ms"]


def test_source_filter(client):
    body = _search(client, q=QUERY, source="misc")
    assert body["hits"]
    assert {h["source"] for h in body["hits"]} == {"misc"}
    both = _search(client, q=QUERY, source="misc, food")
    assert {h["source"] for h in both["hits"]} == {"misc", "food"}
    repeated = client.get(
        "/api/search", params=[("q", QUERY), ("source", "misc"), ("source", "food")]
    )
    assert {h["source"] for h in repeated.json()["hits"]} == {"misc", "food"}
    posted = client.post("/api/search", json={"q": QUERY, "source": ["misc"]})
    assert {h["source"] for h in posted.json()["hits"]} == {"misc"}


def test_doc_id_filter(client):
    body = _search(client, q=QUERY, doc_id="d1,d12", mode="vector")
    assert {h["doc_id"] for h in body["hits"]} == {"d1", "d12"}


def test_group_by_doc_returns_unique_docs(client):
    # Every chunk of the long d12 document matches, so ungrouped it repeats.
    params = {"q": "word3 word20 word33 espresso", "mode": "vector", "k": 20}
    ungrouped = [h["doc_id"] for h in _search(client, **params)["hits"]]
    assert len(ungrouped) > len(set(ungrouped))
    grouped = [
        h["doc_id"] for h in _search(client, **params, group_by_doc="true")["hits"]
    ]
    assert grouped
    assert len(grouped) == len(set(grouped))


def test_pages_follow_on_without_overlap(client):
    first = _search(client, q=QUERY, mode="vector", k=3)
    assert (first["offset"], first["next_offset"]) == (0, 3)
    second = _search(client, q=QUERY, mode="vector", k=3, offset=3)
    assert (second["offset"], second["next_offset"]) == (3, 6)
    ids = [h["chunk_id"] for h in first["hits"] + second["hits"]]
    assert len(ids) == len(set(ids)) == 6
    whole = _search(client, q=QUERY, mode="vector", k=6)
    assert [h["chunk_id"] for h in whole["hits"]] == ids


def test_last_page_has_no_next_offset(client):
    # Only d6 and d12 contain "espresso": a short page ends the results.
    body = _search(client, q="espresso", mode="bm25", k=10)
    assert 0 < len(body["hits"]) < 10
    assert body["next_offset"] is None
    # Past the deepest allowed offset there is no next page either.
    deep = _search(client, q=QUERY, mode="vector", k=1, offset=1000)
    assert deep["next_offset"] is None


@pytest.mark.parametrize(
    "params",
    [
        {"q": QUERY, "k": 0},
        {"q": QUERY, "k": 101},
        {"q": QUERY, "mode": "fuzzy"},
        {"q": ""},
        {"q": "   "},
        {"q": "x" * 513},
        {},
        {"q": QUERY, "offset": -1},
        {"q": QUERY, "offset": 1001},
        {"q": QUERY, "candidates": 5},
        {"q": QUERY, "nprobes": 0},
        {"q": QUERY, "min_words": -1},
        {"q": QUERY, "source": ",".join(f"s{i}" for i in range(101))},
        {"q": QUERY, "top_k": 5},  # unknown fields are errors, not ignored
    ],
)
def test_validation_errors(client, params):
    assert client.get("/api/search", params=params).status_code == 422


def test_post_validation_errors(client):
    assert client.post("/api/search", json={"q": QUERY, "mode": "x"}).status_code == 422
    assert client.post("/api/search", json={"q": QUERY, "k": 500}).status_code == 422
    too_many = {"q": QUERY, "doc_id": [f"d{i}" for i in range(101)]}
    assert client.post("/api/search", json=too_many).status_code == 422


def test_unset_tuning_params_come_from_settings(engine, monkeypatch):
    seen = []
    search = engine.search

    def spy(query, params):
        seen.append(params)
        return search(query, params)

    monkeypatch.setattr(engine, "search", spy)
    settings = make_settings(rrf_k=7, refine_factor=2, nprobes=33, rerank_depth=9)
    with TestClient(create_app(engine, settings)) as client:
        _search(client, q=QUERY, candidates=20)
    params = seen[0]
    assert (params.candidates, params.rrf_k, params.refine_factor) == (20, 7, 2)
    assert (params.nprobes, params.rerank_depth) == (33, 9)


def test_rerank_without_a_reranker_is_a_400(plain_engine):
    with TestClient(create_app(plain_engine, make_settings())) as client:
        response = client.get("/api/search", params={"q": QUERY, "rerank": "true"})
        assert response.status_code == 400
        assert "reranker" in response.json()["detail"]
        assert client.get("/readyz").json()["rerank"] is False
        assert _search(client, q=QUERY)["hits"]


def test_a_slow_search_times_out_with_504(engine, monkeypatch):
    search = engine.search

    def slow(query, params):
        time.sleep(0.3)
        return search(query, params)

    monkeypatch.setattr(engine, "search", slow)
    settings = make_settings(request_timeout_s=0.05)
    with TestClient(create_app(engine, settings)) as client:
        response = client.get("/api/search", params={"q": QUERY})
    assert response.status_code == 504
    assert "timed out" in response.json()["detail"]


def test_an_unhandled_error_is_a_json_500_with_the_request_id(engine, monkeypatch):
    def broken(query, params):
        raise RuntimeError("index corrupted")

    monkeypatch.setattr(engine, "search", broken)
    with TestClient(create_app(engine, make_settings())) as client:
        response = client.get("/api/search", params={"q": QUERY})
    assert response.status_code == 500
    body = response.json()
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert "corrupted" not in response.text  # internals stay in the log


# --- retrieve (what a shard answers to a router) -------------------------------


def test_retrieve_returns_unfused_lists_per_retriever(client):
    response = client.post("/api/retrieve", json={"q": QUERY, "depth": 4})
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"query", "mode", "depth", "collection", "lists", "timings_ms"}
    assert (body["mode"], body["depth"], body["collection"]) == ("hybrid", 4, "tiny")
    assert list(body["lists"]) == ["bm25", "vector"]
    assert len(body["lists"]["vector"]) == 4
    assert len(body["lists"]["bm25"]) == 2  # only d6 and d12 contain a query word
    for name, hits in body["lists"].items():
        assert set(hits[0]) == HIT_KEYS
        assert [h["ranks"] for h in hits] == [
            {name: r} for r in range(1, len(hits) + 1)
        ]
    assert {"embed", "ann", "bm25", "total"} <= set(body["timings_ms"])
    # the same chunks a single-retriever search returns, in the same order
    for name in ("bm25", "vector"):
        alone = _search(client, q=QUERY, mode=name, k=4)
        assert [h["chunk_id"] for h in body["lists"][name]] == [
            h["chunk_id"] for h in alone["hits"]
        ]


def test_retrieve_passes_filters_and_one_mode(client):
    body = client.post(
        "/api/retrieve",
        json={"q": QUERY, "mode": "bm25", "source": "food,misc", "depth": 50},
    ).json()
    assert list(body["lists"]) == ["bm25"]
    assert {h["source"] for h in body["lists"]["bm25"]} <= {"food", "misc"}


@pytest.mark.parametrize(
    "body",
    [
        {"q": QUERY, "depth": 0},
        {"q": QUERY, "depth": 2001},
        {"q": QUERY, "k": 5},
        {"q": " "},
        {"q": QUERY, "mode": "fuzzy"},
    ],
)
def test_retrieve_validation(client, body):
    assert client.post("/api/retrieve", json=body).status_code == 422


def test_retrieve_is_post_only(client):
    assert client.get("/api/retrieve", params={"q": QUERY}).status_code == 405


def test_retrieve_vector_mode_needs_an_embedder(indexed):
    engine = SearchEngine(indexed, None)
    try:
        with TestClient(create_app(engine, make_settings())) as client:
            response = client.post("/api/retrieve", json={"q": QUERY})
            assert response.status_code == 400
            assert "vector search" in response.json()["detail"]
            ok = client.post("/api/retrieve", json={"q": QUERY, "mode": "bm25"})
            assert ok.status_code == 200
    finally:
        engine.close()


# --- collection and documents -------------------------------------------------


def test_collection_info(client):
    response = client.get("/api/collection")
    assert response.status_code == 200
    info = response.json()
    assert info["name"] == "tiny"
    assert info["bm25"]["docs"] > 0
    assert info["vector"]["rows"] == info["bm25"]["docs"]


def test_upsert_documents(engine, fake_updates):
    settings = make_settings(admin_api_keys=["admin-key"])
    doc = {"doc_id": "n1", "title": "New", "text": "fresh text", "source": "news"}
    with TestClient(create_app(engine, settings)) as client:
        response = client.post(
            "/api/documents", json={"documents": [doc]}, headers=ADMIN
        )
    assert response.status_code == 200, response.text
    assert response.json() == {"upserted": 1}
    (_, collection, documents, embedder), refresh = fake_updates
    assert collection is engine.collection
    assert documents == [doc]
    assert embedder is engine.embedder
    assert refresh == ("refresh",)


def test_delete_documents(engine, fake_updates):
    settings = make_settings(admin_api_keys=["admin-key"])
    with TestClient(create_app(engine, settings)) as client:
        response = client.post(
            "/api/documents/delete", json={"doc_ids": ["d1", "d2"]}, headers=ADMIN
        )
    assert response.status_code == 200, response.text
    assert response.json() == {"deleted": 2}
    assert fake_updates == [("delete", engine.collection, ["d1", "d2"]), ("refresh",)]


def test_written_documents_are_searchable_at_once(engine):
    # The real updates module, end to end: write, refresh, search.
    settings = make_settings(admin_api_keys=["admin-key"])
    doc = {
        "doc_id": "n1",
        "title": "Quokka",
        "text": "The quokka is a small marsupial found on Rottnest Island.",
        "source": "nature",
    }

    def top(client, mode):
        params = {"q": "quokka marsupial", "mode": mode, "k": 1}
        response = client.get("/api/search", params=params, headers=ADMIN)
        assert response.status_code == 200, response.text
        return [h["doc_id"] for h in response.json()["hits"]]

    with TestClient(create_app(engine, settings)) as client:
        rows = _sample("semsearch_index_rows", index="bm25")
        upserted = client.post(
            "/api/documents", json={"documents": [doc]}, headers=ADMIN
        )
        assert upserted.status_code == 200, upserted.text
        assert top(client, "bm25") == ["n1"]
        assert top(client, "vector") == ["n1"]
        assert _sample("semsearch_index_rows", index="bm25") == rows + 1
        deleted = client.post(
            "/api/documents/delete", json={"doc_ids": ["n1"]}, headers=ADMIN
        )
        assert deleted.status_code == 200, deleted.text
        assert top(client, "bm25") == []
        assert _sample("semsearch_index_rows", index="bm25") == rows


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/documents", {"documents": []}),
        ("/api/documents", {"documents": [{"doc_id": "x", "text": ""}]}),
        ("/api/documents", {"documents": [{"text": "no id"}]}),
        (
            "/api/documents",
            {"documents": [{"doc_id": f"d{i}", "text": "t"} for i in range(1001)]},
        ),
        ("/api/documents/delete", {"doc_ids": []}),
        ("/api/documents/delete", {"doc_ids": [f"d{i}" for i in range(1001)]}),
    ],
)
def test_document_validation(engine, fake_updates, path, body):
    settings = make_settings(admin_api_keys=["admin-key"])
    with TestClient(create_app(engine, settings)) as client:
        assert client.post(path, json=body, headers=ADMIN).status_code == 422
    assert fake_updates == []


# --- operations ---------------------------------------------------------------


def test_healthz_and_readyz(engine):
    app = create_app(engine, make_settings())
    client = TestClient(app)
    # before start-up (no lifespan yet): alive, not ready
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").status_code == 503
    with client:
        ready = client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json() == {"status": "ready", "collection": "tiny", "rerank": True}
    # after shutdown started
    assert client.get("/readyz").status_code == 503
    assert client.get("/healthz").status_code == 200


def test_metrics(client, indexed):
    labels = {"route": "/api/search", "method": "GET", "status": "200"}
    before = _sample("semsearch_http_requests_total", **labels)
    _search(client, q=QUERY)
    client.get("/no/such/path")
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    text = response.text
    assert "semsearch_stage_seconds" in text
    assert "semsearch_http_requests_total" in text
    assert _sample("semsearch_http_requests_total", **labels) == before + 1
    # unknown paths share one label value, so they can't blow up cardinality
    assert 'route="other"' in text
    assert "/no/such/path" not in text
    chunks = json.loads(indexed.chunks_json.read_text())["n_chunks"]
    assert _sample("semsearch_index_rows", index="bm25") == chunks
    assert _sample("semsearch_index_rows", index="vector") == chunks


def test_request_id_is_echoed_or_generated(client):
    response = client.get("/healthz", headers={"X-Request-ID": "req-42.a:b"})
    assert response.headers["X-Request-ID"] == "req-42.a:b"
    generated = client.get("/healthz").headers["X-Request-ID"]
    assert re.fullmatch(r"[0-9a-f]{32}", generated)
    # a malformed id (log injection, oversized) is replaced, not echoed
    for bad in ["has space", "x" * 200, "a\\nb"]:
        echoed = client.get("/healthz", headers={"X-Request-ID": bad})
        assert re.fullmatch(r"[0-9a-f]{32}", echoed.headers["X-Request-ID"])


def test_a_traceparent_header_makes_the_request_span_a_child(engine, spans):
    exporter, _ = spans
    trace_id, parent_id = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
    with TestClient(create_app(engine, make_settings())) as client:
        client.post(
            "/api/retrieve",
            json={"q": QUERY, "mode": "bm25"},
            headers={"traceparent": f"00-{trace_id}-{parent_id}-01"},
        )
        client.get("/healthz")
    server = [s for s in exporter.get_finished_spans() if s.kind.name == "SERVER"]
    joined, alone = server
    assert joined.name == "POST /api/retrieve"
    assert format(joined.context.trace_id, "032x") == trace_id
    assert format(joined.parent.span_id, "016x") == parent_id
    assert alone.parent is None  # no header: a new trace, as before


def test_access_log_is_one_json_line_per_request(engine, capsys):
    with TestClient(create_app(engine, make_settings())) as client:
        capsys.readouterr()
        client.get("/api/search", params={"q": QUERY}, headers={"X-Request-ID": "r1"})
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    access = [e for e in lines if e["logger"] == "semsearch.access"]
    assert len(access) == 1
    entry = access[0]
    assert entry["method"] == "GET"
    assert entry["route"] == "/api/search"
    assert entry["status"] == 200
    assert entry["request_id"] == "r1"
    assert entry["client"] == "testclient"
    assert entry["duration_ms"] > 0
    assert entry["level"] == "info"


def test_index_page_with_a_strict_csp(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "semantic-search-at-scale" in response.text
    csp = response.headers["Content-Security-Policy"]
    assert "default-src 'none'" in csp
    assert "unsafe-inline" not in csp
    # the page's only script and style are inline, and allowed by hash
    assert "<script src" not in response.text
    for tag in ("script", "style"):
        bodies = re.findall(rf"<{tag}>(.*?)</{tag}>", response.text, flags=re.S)
        assert bodies
        for body in bodies:
            digest = base64.b64encode(hashlib.sha256(body.encode()).digest())
            assert f"'sha256-{digest.decode()}'" in csp


def test_app_opens_its_own_engine_from_the_environment(indexed, data_dir, monkeypatch):
    # What `semsearch serve` sets up; the overlap reranker stands in for the
    # cross-encoder so no model is loaded.
    monkeypatch.setenv("SEMSEARCH_COLLECTION", "tiny")
    monkeypatch.setenv("SEMSEARCH_SERVE_RERANK", "1")
    settings = make_settings(data_dir=data_dir, rerank_backend="overlap")
    app = create_app(settings=settings)
    with TestClient(app) as client:
        assert client.get("/readyz").json()["rerank"] is True
        body = _search(client, q=QUERY, rerank="true", k=3)
        assert body["collection"] == "tiny"
        assert body["hits"][0]["doc_id"] == "d6"
    assert app.state.engine is None
    assert app.state.ready is False
