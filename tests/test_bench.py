"""The benchmark harness, offline: the tiny indexed corpus, the hash embedder and
an ``httpx.MockTransport`` standing in for the server."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from semsearch.bench import common
from semsearch.bench.common import metadata, seeded_sample, write_result
from semsearch.bench.ingest import ingest_report
from semsearch.bench.load import Sample, run_load, summarize
from semsearch.bench.recall import (
    exact_topk,
    pseudo_queries,
    run_recall,
    tie_aware_recall,
)
from semsearch.bench.relevance import run_relevance
from semsearch.bench.report import (
    END,
    START,
    load_results,
    render_markdown,
    update_readme,
)
from semsearch.collection import read_json
from semsearch.metrics import overlap_at_k
from semsearch.search import SearchEngine
from semsearch.vector_index import open_table


def quiet(_: str) -> None:
    pass


def n_chunks(collection) -> int:
    return int(read_json(collection.chunks_json)["n_chunks"])


# common ----------------------------------------------------------------------


def test_metadata_has_everything_needed_to_reproduce_a_run():
    meta = metadata(seed=7, params={"k": 10})
    assert {
        "timestamp",
        "command",
        "seed",
        "params",
        "hardware",
        "versions",
        "git",
    } <= meta.keys()
    assert meta["seed"] == 7 and meta["params"] == {"k": 10}
    assert set(meta["versions"]) == set(common.PACKAGES)
    assert meta["versions"]["numpy"] == np.__version__
    assert set(meta["git"]) == {"commit", "dirty"}
    assert {"machine", "system", "python", "cpu_count"} <= meta["hardware"].keys()
    assert meta["timestamp"].endswith("+00:00")
    json.dumps(meta)


def test_absent_packages_are_null():
    assert common.package_versions(("no-such-distribution-x",)) == {
        "no-such-distribution-x": None
    }


def test_command_line_drops_the_program_directory():
    argv = ["/home/someone/.venv/bin/semsearch", "bench", "recall", "scifact"]
    assert common.command_line(argv) == "semsearch bench recall scifact"


def test_write_result(tmp_path):
    path = write_result("recall", "msmarco-1m", {"kind": "recall"}, tmp_path / "r")
    assert path == tmp_path / "r" / "recall-msmarco-1m.json"
    assert json.loads(path.read_text()) == {"kind": "recall"}


def test_seeded_sample_is_deterministic_and_keeps_order():
    items = list(range(100))
    first = seeded_sample(items, 10, seed=3)
    assert first == seeded_sample(items, 10, seed=3)
    assert first == sorted(first) and len(set(first)) == 10
    assert seeded_sample(items, None, seed=3) == items
    assert seeded_sample(items, 500, seed=3) == items


# ingest ----------------------------------------------------------------------


def test_ingest_report(indexed):
    report = ingest_report(indexed)
    summary = report["summary"]
    chunks = n_chunks(indexed)
    assert report["kind"] == "ingest" and report["collection"] == "tiny"
    assert summary["docs"] == 12 and summary["chunks"] == chunks
    emb = summary["embedding"]
    assert emb["model"] == "hash-64" and emb["complete"]
    assert emb["shards_embedded"] == summary["shards"] and emb["shards_reused"] == 0
    assert emb["chunks_embedded"] == chunks
    assert summary["vector_index"]["rows"] == chunks
    assert summary["vector_index"]["index_type"] == "FLAT"
    assert summary["bm25"]["chunks"] == chunks
    assert summary["hardware"]["machine"]
    json.dumps(report)


# relevance -------------------------------------------------------------------


def test_relevance_every_mode(indexed, engine):
    report = run_relevance(indexed, engine=engine, progress=quiet)
    results = report["results"]
    assert set(results) == {"bm25", "vector", "hybrid", "hybrid+rerank"}
    assert report["n_queries"] == 3 and report["n_docs"] == 12
    assert report["params"]["group_by_doc"] is True
    for metrics in results.values():
        assert {"ndcg@10", "recall@10", "recall@100", "mrr@10"} <= metrics.keys()
        assert 0.0 <= metrics["ndcg@10"] <= 1.0
        latency = metrics["latency_ms"]
        assert 0 < latency["p50"] <= latency["p95"]
        assert "total" in metrics["stages_ms"]
    assert results["bm25"]["ndcg@10"] > 0
    assert {"bm25", "ann", "embed", "fuse"} <= results["hybrid"]["stages_ms"].keys()
    assert "rerank" in results["hybrid+rerank"]["stages_ms"]
    json.dumps(report)


def test_relevance_on_a_seeded_sample(indexed, engine):
    a = run_relevance(indexed, modes=["bm25"], max_queries=2, engine=engine, seed=1)
    b = run_relevance(indexed, modes=["bm25"], max_queries=2, engine=engine, seed=1)
    assert a["n_queries"] == 2
    assert a["results"]["bm25"]["ndcg@10"] == b["results"]["bm25"]["ndcg@10"]


def test_relevance_rerank_needs_a_reranker(indexed, embedder):
    engine = SearchEngine(indexed, embedder)
    try:
        with pytest.raises(ValueError, match="reranker"):
            run_relevance(indexed, modes=["hybrid+rerank"], engine=engine)
    finally:
        engine.close()


# recall ----------------------------------------------------------------------


def _all_rows(collection) -> np.ndarray:
    rows = np.concatenate(
        [np.asarray(s, dtype=np.float32) for s in collection.iter_embeddings()]
    )
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def test_brute_force_matches_numpy(indexed):
    rows = _all_rows(indexed)
    queries = np.random.default_rng(0).standard_normal((7, rows.shape[1]))
    # tiny blocks, so merging across row blocks, shards and query blocks is tested
    ids, scores = exact_topk(
        indexed, queries.astype(np.float32), 5, block_rows=2, block_queries=3
    )
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    expected = q @ rows.T
    want = np.argsort(-expected, axis=1)[:, :5]
    np.testing.assert_array_equal(ids, want)
    np.testing.assert_allclose(
        scores, np.take_along_axis(expected, want, axis=1), atol=1e-5
    )


def test_brute_force_k_larger_than_the_corpus(indexed):
    queries = np.random.default_rng(1).standard_normal((2, 64)).astype(np.float32)
    ids, _ = exact_topk(indexed, queries, 1000)
    assert ids.shape == (2, n_chunks(indexed))
    assert sorted(ids[0].tolist()) == list(range(n_chunks(indexed)))


def test_tie_aware_recall():
    exact, exact_scores = [1, 2, 3], [0.9, 0.5, 0.5]
    # chunk 4 ties chunk 3 for third place: as good an answer
    assert tie_aware_recall([1, 2, 4], [0.9, 0.5, 0.5], exact, exact_scores, 3) == 1
    assert overlap_at_k([1, 2, 4], exact, 3) == pytest.approx(2 / 3)
    # chunk 5 is worse than the third best: a miss
    assert tie_aware_recall(
        [1, 2, 5], [0.9, 0.5, 0.4], exact, exact_scores, 3
    ) == pytest.approx(2 / 3)


def test_recall_of_a_flat_index_is_exact(indexed, engine):
    report = run_recall(indexed, engine=engine, n_queries=3, progress=quiet)
    assert report["kind"] == "recall" and report["rows"] == n_chunks(indexed)
    assert report["queries"] == {"real": 3, "pseudo": 0}
    # a flat index has no knobs: one row, not a sweep of identical ones
    [row] = report["results"]
    assert row["index_type"] == "FLAT" and row["nprobes"] is None
    assert row["recall@10"] == 1.0
    assert report["exact"]["flat_scan_recall@10"] == 1.0
    assert report["exact"]["flat_scan_queries"] == 3
    assert report["exact"]["exact_numpy_seconds"] >= 0
    latency = row["latency_ms"]
    assert 0 < latency["p50"] <= latency["p95"] <= latency["p99"]
    json.dumps(report)


def test_recall_tops_up_with_pseudo_queries(indexed, engine):
    report = run_recall(indexed, engine=engine, n_queries=8, progress=quiet)
    assert report["queries"] == {"real": 3, "pseudo": 5}
    assert report["n_queries"] == 8

    texts = pseudo_queries(indexed, 5, seed=13)
    assert texts == pseudo_queries(indexed, 5, seed=13)
    chunks = [
        text
        for table in indexed.iter_chunks(["text"])
        for text in table.column("text").to_pylist()
    ]
    for text in texts:
        words = text.split()
        assert 1 <= len(words) <= 12
        assert any(chunk.split()[: len(words)] == words for chunk in chunks)
    # never more than there are chunks, and never the same chunk twice
    assert len(pseudo_queries(indexed, 1000, seed=1)) == n_chunks(indexed)


def test_recall_sweeps_other_index_types_then_restores(indexed, engine):
    before = read_json(indexed.vector_json)
    report = run_recall(
        indexed,
        engine=engine,
        n_queries=3,
        nprobes=(1, 8),
        refine=(1,),
        index_types=["IVF_FLAT"],
        progress=quiet,
    )
    assert [(r["index_type"], r["nprobes"]) for r in report["results"]] == [
        ("IVF_FLAT", 1),
        ("IVF_FLAT", 8),
    ]
    # probing every partition of an IVF_FLAT index is an exhaustive search
    assert report["results"][1]["recall@10"] == 1.0
    [index] = report["indexes"]
    assert index["rebuilt"] and index["build_seconds"] is not None
    assert index["index_bytes"] > 0
    # the collection was flat: the ANN index is gone again, vector.json untouched
    columns = [list(i.columns) for i in open_table(indexed).list_indices()]
    assert ["vector"] not in columns
    assert read_json(indexed.vector_json) == before


# load ------------------------------------------------------------------------


def test_summarize_math():
    samples = [
        Sample(0.0, ms / 1000, 200, timings={"total": ms / 10})
        for ms in (10, 20, 30, 40, 50)
    ]
    samples += [Sample(0.0, 0.001, 500), Sample(0.0, 0.002, None, "ConnectError")]
    s = summarize(samples, 2.0)
    assert (s["count"], s["ok"], s["errors"]) == (7, 5, 2)
    assert s["status_codes"] == {"200": 5, "500": 1}
    assert s["error_types"] == {"ConnectError": 1}
    assert s["qps"] == 2.5  # successful requests only
    latency = s["latency_ms"]  # successful requests only
    assert latency["mean"] == pytest.approx(30)
    assert latency["p50"] == pytest.approx(30)
    assert latency["p95"] == pytest.approx(48)
    assert latency["p99"] == pytest.approx(49.6)
    assert latency["max"] == pytest.approx(50)
    assert s["server_ms"] == {"total": pytest.approx(3.0)}


def test_load_against_a_mock_server(tiny):
    searches: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/health":
            return httpx.Response(200, json={"status": "ok", "collection": "tiny"})
        searches.append(request)
        n = len(searches)
        await asyncio.sleep(0.002)
        if n % 4 == 0:
            return httpx.Response(500, json={"detail": "boom"})
        return httpx.Response(
            200, json={"hits": [], "timings_ms": {"bm25": 1.5, "total": 2.0}}
        )

    duration = 0.2
    report = run_load(
        "http://search.test",
        tiny,
        modes=["bm25", "hybrid+rerank"],
        concurrency=[2],
        duration=duration,
        warmup=0.05,
        api_key="secret-key",
        transport=httpx.MockTransport(handler),
        progress=quiet,
    )
    assert report["kind"] == "load" and report["collection"] == "tiny"
    assert report["server"]["status"] == "ok"
    assert [(r["mode"], r["concurrency"]) for r in report["runs"]] == [
        ("bm25", 2),
        ("hybrid+rerank", 2),
    ]
    for run in report["runs"]:
        assert run["count"] == run["ok"] + run["errors"] > 0
        assert 0 < run["errors"] == run["status_codes"]["500"] < run["count"]
        assert run["status_codes"]["200"] == run["ok"]
        assert run["qps"] == round(run["ok"] / duration, 2)
        latency = run["latency_ms"]
        assert 0 < latency["p50"] <= latency["p95"] <= latency["p99"] <= latency["max"]
        assert run["server_ms"] == {"bm25": 1.5, "total": 2.0}

    first = [r for r in searches if r.url.params["mode"] == "bm25"]
    reranked = [r for r in searches if r.url.params["mode"] == "hybrid"]
    assert first and reranked and len(first) + len(reranked) == len(searches)
    assert all("rerank" not in r.url.params for r in first)
    assert all(r.url.params["rerank"] == "true" for r in reranked)
    assert all(r.url.params["k"] == "10" for r in searches)
    assert all(r.headers["X-API-Key"] == "secret-key" for r in searches)
    assert "secret-key" not in json.dumps(report)  # the key is never recorded


# report ----------------------------------------------------------------------

META = {
    "command": "/home/someone/.venv/bin/semsearch bench recall msmarco-1m",
    "hardware": {"chip": "Apple M3 Pro", "ram_gb": 36, "os": "macOS 15.1"},
    "git": {"commit": "abc1234", "dirty": False},
    "timestamp": "2026-12-06T12:00:00+00:00",
}
SAMPLES = [
    {
        "kind": "ingest",
        "collection": "msmarco-1m",
        "summary": {
            "docs": 1_000_000,
            "chunks": 1_020_000,
            "embedding": {
                "model": "BAAI/bge-small-en-v1.5",
                "device": "mps",
                "chunks_per_sec": 2345.6,
                "docs_per_sec": 2299.0,
            },
            "vector_index": {
                "index_type": "IVF_PQ",
                "load_seconds": 30,
                "index_seconds": 90,
            },
            "bm25": {"seconds": 45},
            "hardware": META["hardware"],
        },
        "metadata": META,
    },
    {
        "kind": "relevance",
        "collection": "scifact",
        "n_queries": 300,
        "n_docs": 5183,
        "results": {
            "bm25": {"ndcg@10": 0.665, "recall@100": 0.908},
            "hybrid": {"ndcg@10": 0.7, "recall@100": 0.95},
        },
        "metadata": META,
    },
    {
        "kind": "recall",
        "collection": "msmarco-1m",
        "rows": 1_020_000,
        "k": 10,
        "results": [
            {
                "index_type": "IVF_PQ",
                "nprobes": n,
                "refine_factor": r,
                "recall@10": recall,
                "latency_ms": {"p50": p50, "p95": p50 * 2},
            }
            for n, r, recall, p50 in [
                (5, 1, 0.80, 1.0),
                (10, 1, 0.90, 2.0),
                (10, 4, 0.89, 2.5),  # slower and worse than (10, 1): dropped
                (20, 4, 0.97, 3.0),
            ]
        ],
        "exact": {
            "flat_scan_latency_ms": {"p50": 120.0, "p95": 150.0},
            "flat_scan_recall@10": 1.0,
        },
        "metadata": META,
    },
    {
        "kind": "load",
        "collection": "msmarco-1m",
        "runs": [
            {
                "mode": "hybrid",
                "concurrency": 8,
                "qps": 412.3,
                "errors": 0,
                "count": 8000,
                "latency_ms": {"p50": 15.0, "p95": 30.0, "p99": 45.0},
            }
        ],
        "metadata": META,
    },
]


def test_render_markdown():
    md = render_markdown(SAMPLES)
    headings = [line for line in md.splitlines() if line.startswith("### ")]
    assert headings == [
        "### Ingestion",
        "### Relevance",
        "### ANN recall",
        "### Latency and throughput",
    ]
    assert "| msmarco-1m | 1,000,000 | 1,020,000 | bge-small-en-v1.5 (mps) |" in md
    assert "2,346" in md
    assert "**0.700 / 0.950**" in md and "| 0.665 / 0.908 |" in md
    assert "0.970" in md and "0.890" not in md  # only the frontier rows
    assert "none (exact scan)" in md and "120.0" in md
    assert "| msmarco-1m | Hybrid | 8 | 412.3 | 15.0 | 30.0 | 45.0 |" in md
    assert "Errors" not in md
    # provenance under every table, with no local paths
    assert md.count("`semsearch bench recall msmarco-1m`") >= 4
    assert "Apple M3 Pro, 36 GB RAM, macOS 15.1" in md
    assert "/home/someone" not in md
    assert "No results yet" in render_markdown([])


def test_update_readme_replaces_only_between_the_markers(tmp_path: Path):
    readme = tmp_path / "README.md"
    head = f"# Title\n\nintro\n\n{START}\n"
    tail = f"{END}\n\n## After\nkeep me\n"
    readme.write_text(f"{head}old table\n{tail}")
    results = tmp_path / "results"
    for sample in SAMPLES:
        write_result(sample["kind"], sample["collection"], sample, results)
    (results / "notes.json").write_text("[1, 2]")  # not a result: skipped
    (results / "broken.json").write_text("{")
    assert len(load_results(results)) == len(SAMPLES)

    assert update_readme(readme, results) is True
    text = readme.read_text()
    assert text.startswith(head) and text.endswith(tail)
    assert "old table" not in text and "412.3" in text
    assert update_readme(readme, results) is False  # nothing new: no rewrite

    readme.write_text("# No markers\n")
    with pytest.raises(ValueError):
        update_readme(readme, results)
