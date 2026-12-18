"""The HTTP API as a shard router (``semsearch serve --shards``), over the tiny
corpus split into two local shard collections."""

from __future__ import annotations

import logging
import re

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from typer.testing import CliRunner

from semsearch.api import create_app
from semsearch.config import Settings
from semsearch.hits import Hit
from semsearch.rerank import OverlapReranker
from semsearch.router import LocalShard, ShardRouter
from semsearch.search import SearchEngine
from semsearch.sharding import shard_for

QUERY = "espresso coffee pressure"
SHARD_NAMES = ["tiny-shard-0-of-2", "tiny-shard-1-of-2"]
HIT_KEYS = set(Hit(chunk_id=0, doc_id="").to_dict()) | {"shard"}
ADMIN = {"X-API-Key": "admin-key"}


def make_settings(**overrides) -> Settings:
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
def shards(shard_collections, embedder):
    return [LocalShard(c.name, SearchEngine(c, embedder)) for c in shard_collections]


@pytest.fixture
def router(shards):
    router = ShardRouter(shards, name="tiny", reranker=OverlapReranker())
    yield router
    router.close()


@pytest.fixture
def client(router):
    with TestClient(create_app(router=router, settings=make_settings())) as client:
        yield client


@pytest.fixture
def admin_client(router):
    settings = make_settings(admin_api_keys=["admin-key"])
    with TestClient(create_app(router=router, settings=settings)) as client:
        client.headers.update(ADMIN)
        yield client


def _search(client, **params):
    response = client.get("/api/search", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def sample(name: str, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


# --- search ------------------------------------------------------------------------ #


def test_search_reports_hits_and_every_shard(client):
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
        "partial",
        "shards",
    }
    assert (body["collection"], body["next_offset"], body["partial"]) == (
        "tiny",
        3,
        False,
    )
    assert len(body["hits"]) == 3 and body["hits"][0]["doc_id"] == "d6"
    for hit in body["hits"]:
        assert set(hit) == HIT_KEYS
        assert hit["shard"] == SHARD_NAMES[shard_for(hit["doc_id"], 2)]
    assert [s["name"] for s in body["shards"]] == SHARD_NAMES
    for shard in body["shards"]:
        assert shard["status"] == "ok" and shard["ms"] >= 0
        assert {"bm25", "embed", "ann", "total"} <= set(shard["timings_ms"])
    assert {"fanout", "merge", "fuse", "total"} <= set(body["timings_ms"])


def test_post_search_and_pages(client):
    posted = client.post("/api/search", json={"q": QUERY, "k": 8, "mode": "vector"})
    assert posted.status_code == 200, posted.text
    whole = [(h["shard"], h["chunk_id"]) for h in posted.json()["hits"]]
    pages = [
        _search(client, q=QUERY, k=4, offset=offset, mode="vector") for offset in (0, 4)
    ]
    assert [p["next_offset"] for p in pages] == [4, 8]
    assert [(h["shard"], h["chunk_id"]) for p in pages for h in p["hits"]] == whole


def test_filters_and_rerank_through_the_router(client):
    body = _search(client, q=QUERY, source="food", rerank="true", k=5)
    assert body["hits"] and {h["source"] for h in body["hits"]} == {"food"}
    assert "rerank" in body["timings_ms"]
    assert all("rerank" in h["ranks"] for h in body["hits"])


def test_a_failed_shard_gives_partial_results_or_a_503(shards, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("index files missing")

    monkeypatch.setattr(shards[1].engine, "retrieve", fail)
    lenient = ShardRouter(shards, name="tiny", min_shards=1)
    with TestClient(create_app(router=lenient, settings=make_settings())) as client:
        body = _search(client, q=QUERY)
    assert body["partial"] is True
    assert [s["status"] for s in body["shards"]] == ["ok", "error"]
    assert body["shards"][1]["error"] == "index files missing"
    assert {h["shard"] for h in body["hits"]} == {SHARD_NAMES[0]}

    strict = ShardRouter(shards, name="tiny")  # every shard must answer
    with TestClient(create_app(router=strict, settings=make_settings())) as client:
        response = client.get("/api/search", params={"q": QUERY})
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["message"] == "1 of 2 shards answered; at least 2 must answer"
    assert [s["status"] for s in detail["shards"]] == ["ok", "error"]
    strict.close()


def test_rerank_needs_a_reranker_in_the_router(shards):
    router = ShardRouter(shards)
    with TestClient(create_app(router=router, settings=make_settings())) as client:
        response = client.get("/api/search", params={"q": QUERY, "rerank": "true"})
        assert response.status_code == 400
        assert client.get("/readyz").json()["rerank"] is False
    router.close()


def test_validation_is_the_same_as_for_one_collection(client):
    assert client.get("/api/search", params={"q": QUERY, "k": 0}).status_code == 422
    assert client.get("/api/search", params={"q": QUERY, "top_k": 5}).status_code == 422


def test_a_router_does_not_serve_retrieve(client):
    assert client.post("/api/retrieve", json={"q": QUERY}).status_code == 404


# --- collection, readiness, metrics ----------------------------------------------- #


def test_collection_describes_the_shards(client, router):
    response = client.get("/api/collection")
    assert response.status_code == 200
    assert response.json() == router.info()
    assert [s["name"] for s in response.json()["shards"]] == SHARD_NAMES


def test_readyz(router):
    app = create_app(router=router, settings=make_settings())
    client = TestClient(app)
    assert client.get("/readyz").status_code == 503
    with client:
        assert client.get("/readyz").json() == {
            "status": "ready",
            "collection": "tiny",
            "rerank": True,
            "shards": 2,
        }
    assert client.get("/readyz").status_code == 503
    assert app.state.router is router  # passed in: not closed by the app


def test_metrics_are_labelled_per_shard(client):
    before = sample(
        "semsearch_shard_requests_total", shard=SHARD_NAMES[1], op="search", status="ok"
    )
    _search(client, q=QUERY)
    text = client.get("/metrics").text
    assert (
        'semsearch_shard_requests_total{op="search",shard="tiny-shard-1-of-2"' in text
    )
    assert "semsearch_shard_request_seconds_bucket" in text
    assert 'semsearch_sharded_searches_total{outcome="complete"}' in text
    assert (
        sample(
            "semsearch_shard_requests_total",
            shard=SHARD_NAMES[1],
            op="search",
            status="ok",
        )
        == before + 1
    )


# --- writes ------------------------------------------------------------------------- #


def test_writes_through_the_router_reach_the_owning_shard(admin_client):
    client = admin_client
    docs = [
        {"doc_id": f"n{i}", "title": "Quokka", "text": f"quokka marsupial {i}"}
        for i in range(4)
    ]
    response = client.post("/api/documents", json={"documents": docs})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["upserted"] == 4
    owners = {d["doc_id"]: SHARD_NAMES[shard_for(d["doc_id"], 2)] for d in docs}
    assert set(body["shards"]) == set(owners.values())
    hits = _search(client, q="quokka marsupial", mode="bm25", k=10)["hits"]
    assert {h["doc_id"]: h["shard"] for h in hits} == owners

    deleted = client.post("/api/documents/delete", json={"doc_ids": ["n0", "n1"]})
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["deleted_docs"] == 2
    left = _search(client, q="quokka marsupial", mode="bm25", k=10)["hits"]
    assert {h["doc_id"] for h in left} == {"n2", "n3"}


def test_writes_need_an_admin_key(client, router):
    doc = {"doc_id": "n1", "text": "x"}
    response = client.post("/api/documents", json={"documents": [doc]})
    assert response.status_code == 403  # no admin keys: writes are disabled
    settings = make_settings(api_keys=["user-key"], admin_api_keys=["admin-key"])
    with TestClient(create_app(router=router, settings=settings)) as keyed:
        response = keyed.post(
            "/api/documents",
            json={"documents": [doc]},
            headers={"X-API-Key": "user-key"},
        )
    assert response.status_code == 403


def test_a_failed_shard_write_is_a_502(router, shards, monkeypatch):
    def fail(docs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(shards[shard_for("n0", 2)], "upsert", fail)
    settings = make_settings(admin_api_keys=["admin-key"])
    with TestClient(create_app(router=router, settings=settings)) as client:
        response = client.post(
            "/api/documents",
            json={"documents": [{"doc_id": "n0", "text": "x"}]},
            headers=ADMIN,
        )
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert "retrying the whole request is safe" in detail["message"]
    assert detail["shards"] == [
        {
            "name": SHARD_NAMES[shard_for("n0", 2)],
            "status": "error",
            "ms": detail["shards"][0]["ms"],
            "error": "disk full",
        }
    ]


# --- what `semsearch serve --shards` sets up ---------------------------------------- #


def test_the_app_opens_a_router_from_the_environment(
    shard_collections, data_dir, monkeypatch
):
    monkeypatch.setenv("SEMSEARCH_SHARDS", ",".join(SHARD_NAMES))
    monkeypatch.setenv("SEMSEARCH_SERVE_RERANK", "1")
    settings = make_settings(data_dir=data_dir, rerank_backend="overlap")
    app = create_app(settings=settings)
    with TestClient(app) as client:
        assert client.get("/readyz").json()["shards"] == 2
        body = _search(client, q=QUERY, rerank="true", k=3)
        assert body["collection"] == "shards"
        assert body["hits"][0]["doc_id"] == "d6"
    assert app.state.router is None and app.state.engine is None


def test_an_empty_shards_variable_serves_one_collection(indexed, data_dir, monkeypatch):
    monkeypatch.setenv("SEMSEARCH_SHARDS", "")
    monkeypatch.setenv("SEMSEARCH_COLLECTION", "tiny")
    monkeypatch.setenv("SEMSEARCH_SERVE_RERANK", "0")
    settings = make_settings(data_dir=data_dir, shards="elsewhere.toml")
    with TestClient(create_app(settings=settings)) as client:
        ready = client.get("/readyz").json()
        assert ready == {"status": "ready", "collection": "tiny", "rerank": False}
        assert "shards" not in _search(client, q=QUERY)


def test_the_shards_setting():
    assert make_settings().shards is None
    assert make_settings(shards="  ").shards is None
    assert make_settings(shards="map.toml").shards == "map.toml"


SERVE_VARS = ("SEMSEARCH_SHARDS", "SEMSEARCH_COLLECTION", "SEMSEARCH_SERVE_RERANK")


@pytest.fixture
def serve_env(monkeypatch):
    """What `serve` hands the app through the environment when it starts
    uvicorn. `serve` writes os.environ; monkeypatch puts it back."""
    import os

    for name in SERVE_VARS:
        monkeypatch.setenv(name, "unset")
        monkeypatch.delenv(name)
    started = []

    def run(*args, **kwargs):
        started.append({name: os.environ.get(name) for name in SERVE_VARS})

    monkeypatch.setattr("uvicorn.run", run)
    return started


def test_serve_with_shards_starts_a_router(serve_env, tmp_path):
    from semsearch.cli import app

    path = tmp_path / "map.toml"
    path.write_text('[[shards]]\nurl = "http://a.test"\n')
    result = CliRunner().invoke(app, ["serve", "--shards", str(path), "--no-rerank"])
    assert result.exit_code == 0, result.output
    (env,) = serve_env
    assert env["SEMSEARCH_SHARDS"] == str(path)
    assert env["SEMSEARCH_SERVE_RERANK"] == "0"


def test_serve_takes_the_shard_map_from_the_settings(serve_env):
    from semsearch.cli import app

    result = CliRunner().invoke(app, ["serve"], env={"SEMSEARCH_SHARDS": "a,b"})
    assert result.exit_code == 0, result.output
    assert serve_env[0]["SEMSEARCH_SHARDS"] == "a,b"


def test_serve_collection_overrides_the_shards_setting(serve_env):
    from semsearch.cli import app

    result = CliRunner().invoke(
        app, ["serve", "--collection", "tiny"], env={"SEMSEARCH_SHARDS": "a,b"}
    )
    assert result.exit_code == 0, result.output
    (env,) = serve_env
    assert (env["SEMSEARCH_SHARDS"], env["SEMSEARCH_COLLECTION"]) == ("", "tiny")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--shards", "a,b", "--collection", "c"], "not both"),
        (["--shards", "missing.toml"], "missing.toml"),
        (["--shards", "ftp://x"], "'ftp://x'"),
    ],
)
def test_serve_refuses_a_bad_shard_map(serve_env, args, message):
    from semsearch.cli import app

    result = CliRunner().invoke(app, ["serve", *args])
    assert result.exit_code != 0
    # Rich colours the error box when it detects CI; compare the plain text.
    assert message in re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert serve_env == []
