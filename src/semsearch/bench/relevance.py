"""Relevance on public qrels: nDCG@10, recall@10/100 and MRR@10 per mode.

Ranking is per document (``group_by_doc``): a document's best chunk stands for
it, which is how BEIR and MS MARCO judge relevance. Each mode also records the
per-query latency in-process (no HTTP) and the mean time of each stage.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from semsearch.bench.common import (
    latency_summary,
    load_queries,
    mean_stages,
    metadata,
    seeded_sample,
    split_mode,
)
from semsearch.collection import Collection, read_json
from semsearch.datasets import load_qrels
from semsearch.metrics import mean_metrics
from semsearch.search import SearchEngine, SearchParams, open_engine

DEFAULT_MODES = ("bm25", "vector", "hybrid", "hybrid+rerank")


def _n_docs(collection: Collection) -> int | None:
    for manifest in (
        read_json(collection.chunks_json),
        read_json(collection.dataset_json),
    ):
        if manifest and manifest.get("n_docs") is not None:
            return int(manifest["n_docs"])
    return None


def run_relevance(
    collection: Collection,
    *,
    modes: Sequence[str] = DEFAULT_MODES,
    max_queries: int | None = None,
    k: int = 100,
    candidates: int = 300,
    rerank_depth: int = 100,
    engine: SearchEngine | None = None,
    seed: int = 13,
    progress: Callable[[str], Any] = print,
) -> dict:
    """Evaluate each mode on the collection's judged queries.

    ``max_queries`` evaluates a seeded random sample instead of every query.
    ``k`` documents are ranked per query (enough for recall@100); each
    retriever fetches ``candidates`` chunks, and ``+rerank`` modes rerank the
    top ``rerank_depth`` fused chunks.
    """
    parsed = {mode: split_mode(mode) for mode in modes}
    qrels = load_qrels(collection.qrels)
    judged = [
        (qid, text)
        for qid, text in load_queries(collection)
        if any(rel > 0 for rel in qrels.get(qid, {}).values())
    ]
    if not judged:
        raise ValueError(f"{collection.name}: no queries with relevance judgements")
    queries = seeded_sample(judged, max_queries, seed)
    sample_qrels = {qid: qrels[qid] for qid, _ in queries}
    defaults = SearchParams()
    params = {
        "modes": list(modes),
        "max_queries": max_queries,
        "k": k,
        "candidates": candidates,
        "rerank_depth": rerank_depth,
        "rrf_k": defaults.rrf_k,
        "nprobes": defaults.nprobes,
        "refine_factor": defaults.refine_factor,
        "group_by_doc": True,
    }

    owned = engine is None
    if engine is None:
        engine = open_engine(
            collection,
            rerank=any(rerank for _, rerank in parsed.values()),
            with_vectors=any(base != "bm25" for base, _ in parsed.values()),
        )
    try:
        for mode, (_, rerank) in parsed.items():
            if rerank and engine.reranker is None:
                raise ValueError(f"mode {mode!r} needs an engine with a reranker")
        if engine.reranker is not None:
            params["reranker"] = getattr(engine.reranker, "name", None)
        if engine.embedder is not None:
            params["embedder"] = getattr(engine.embedder, "name", None)

        results: dict[str, dict] = {}
        for mode, (base, rerank) in parsed.items():
            search_params = SearchParams(
                k=k,
                mode=base,
                rerank=rerank,
                candidates=candidates,
                rerank_depth=rerank_depth,
                group_by_doc=True,
            )
            # one untimed query first: lazy loading must not count as latency
            engine.search(queries[0][1], search_params)
            runs: dict[str, Sequence[str]] = {}
            latencies: list[float] = []
            stages: list[dict[str, float]] = []
            every = max(1, len(queries) // 10)
            for i, (qid, text) in enumerate(queries, start=1):
                started = time.perf_counter()
                result = engine.search(text, search_params)
                latencies.append((time.perf_counter() - started) * 1000)
                runs[qid] = [hit.doc_id for hit in result.hits]
                stages.append(result.timings_ms)
                if i % every == 0 and i < len(queries):
                    progress(f"  {mode}: {i:,}/{len(queries):,} queries")
            entry: dict[str, Any] = dict(mean_metrics(runs, sample_qrels))
            entry["latency_ms"] = latency_summary(latencies)
            entry["stages_ms"] = mean_stages(stages)
            results[mode] = entry
            progress(
                f"{mode}: nDCG@10 {entry['ndcg@10']:.4f}  "
                f"recall@100 {entry['recall@100']:.4f}  "
                f"MRR@10 {entry['mrr@10']:.4f}  "
                f"p50 {entry['latency_ms']['p50']:.1f} ms"
            )
    finally:
        if owned:
            engine.close()

    return {
        "kind": "relevance",
        "collection": collection.name,
        "n_queries": len(queries),
        "n_docs": _n_docs(collection),
        "params": params,
        "results": results,
        "metadata": metadata(seed=seed, params=params),
    }
