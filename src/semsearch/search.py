"""The query path: BM25 and vector retrieval, RRF fusion, optional rerank.

``mode`` is ``bm25``, ``vector`` or ``hybrid``. Every response carries the time
each stage took, so latency can be broken down, not only totalled.

``SearchEngine.retrieve`` runs the retrieval stages alone and returns each
retriever's ranked list unfused: it is what a shard answers to a router
(``router.py``), which merges the lists of every shard and then fuses, reranks
and pages them as ``search`` does for one collection.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from semsearch.bm25 import BM25Index
from semsearch.collection import Collection
from semsearch.embed import Embedder
from semsearch.filters import Filters
from semsearch.fusion import rrf
from semsearch.hits import Hit, dedupe_docs
from semsearch.observability import SEARCHES, Stages
from semsearch.rerank import Reranker
from semsearch.vector_index import VectorIndex

MODES = ("bm25", "vector", "hybrid")


@dataclass
class SearchParams:
    k: int = 10
    offset: int = 0  # pagination: skip this many results
    mode: str = "hybrid"
    rerank: bool = False
    filters: Filters | None = None
    candidates: int = 100  # per retriever, before fusion
    rerank_depth: int = 50
    rrf_k: int = 60
    nprobes: int = 80
    refine_factor: int = 4
    group_by_doc: bool = False
    exact: bool = False  # brute-force vector search (for recall benchmarks)


@dataclass
class SearchResult:
    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "hits": [h.to_dict() for h in self.hits],
            "timings_ms": self.timings_ms,
        }


@dataclass
class Retrieval:
    """Each retriever's ranked list, unfused, e.g. ``{"bm25": [...], "vector":
    [...]}``, and the time each retrieval stage took."""

    lists: dict[str, list[Hit]]
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "lists": {
                name: [h.to_dict() for h in hits] for name, hits in self.lists.items()
            },
            "timings_ms": self.timings_ms,
        }


def search_depth(params: SearchParams) -> int:
    """How deep each retriever goes: enough for fusion, the rerank stage and
    the requested page (and for k distinct documents when chunks are grouped)."""
    depth = max(params.offset + params.k, params.candidates)
    if params.rerank:
        depth = max(depth, params.rerank_depth)
    return depth


def rerank_hits(
    reranker: Reranker | None,
    query: str,
    hits: list[Hit],
    params: SearchParams,
    stages: Stages,
) -> list[Hit]:
    """The rerank stage, when asked for and a reranker is loaded.

    A reranked query pages through one fixed list: the top `rerank_depth` fused
    hits in cross-encoder order. Hits below it are dropped rather than appended
    in fused order, so a page never mixes the two orders and every page is a
    slice of the same ranking."""
    if not (params.rerank and reranker is not None and hits):
        return hits
    with stages.stage("rerank"):
        head = hits[: params.rerank_depth]
        scores = reranker.score(query, [h.text for h in head])
        for hit, score in zip(head, scores, strict=True):
            hit.scores["rerank"] = score
            hit.score = score
        head.sort(key=lambda h: -h.score)
        for rank, hit in enumerate(head, start=1):
            hit.ranks["rerank"] = rank
    return head


class SearchEngine:
    def __init__(
        self,
        collection: Collection,
        embedder: Embedder | None,
        reranker: Reranker | None = None,
        *,
        parallel: bool = True,
    ) -> None:
        self.collection = collection
        self.embedder = embedder
        self.reranker = reranker
        self.bm25 = BM25Index(collection)
        self.vector = VectorIndex(collection) if embedder is not None else None
        # BM25 and the vector search run side by side in hybrid mode.
        self._pool = ThreadPoolExecutor(max_workers=2) if parallel else None

    def refresh(self) -> None:
        """Pick up index writes (upserts, deletes) made since opening."""
        self.bm25.refresh()
        if self.vector is not None:
            self.vector.refresh()

    def close(self) -> None:
        if self._pool:
            self._pool.shutdown(wait=False)

    def _vector_hits(
        self, query: str, params: SearchParams, depth: int, stages: Stages
    ) -> list[Hit]:
        if self.vector is None or self.embedder is None:
            raise RuntimeError("vector search needs an embedder")
        with stages.stage("embed"):
            vector = self.embedder.embed_queries([query])[0]
        with stages.stage("ann"):
            return self.vector.search(
                vector,
                depth,
                filters=params.filters,
                nprobes=params.nprobes,
                refine_factor=params.refine_factor,
                exact=params.exact,
            )

    def _bm25_hits(
        self, query: str, params: SearchParams, depth: int, stages: Stages
    ) -> list[Hit]:
        with stages.stage("bm25"):
            return self.bm25.search(query, depth, filters=params.filters)

    def _retrieve(
        self, query: str, params: SearchParams, depth: int, stages: Stages
    ) -> dict[str, list[Hit]]:
        if params.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if params.mode == "bm25":
            return {"bm25": self._bm25_hits(query, params, depth, stages)}
        if params.mode == "vector":
            return {"vector": self._vector_hits(query, params, depth, stages)}
        if self._pool:
            bm25_future = self._pool.submit(
                self._bm25_hits, query, params, depth, stages
            )
            vector_hits = self._vector_hits(query, params, depth, stages)
            bm25_hits = bm25_future.result()
        else:
            bm25_hits = self._bm25_hits(query, params, depth, stages)
            vector_hits = self._vector_hits(query, params, depth, stages)
        return {"bm25": bm25_hits, "vector": vector_hits}

    def retrieve(
        self,
        query: str,
        params: SearchParams | None = None,
        *,
        depth: int | None = None,
    ) -> Retrieval:
        """The retrieval stages alone: each retriever's top ``depth`` chunks
        (default: what ``search`` would fetch for ``params``), unfused. In
        hybrid mode BM25 and the vector search run side by side."""
        params = params or SearchParams()
        stages = Stages()
        started = time.perf_counter()
        lists = self._retrieve(
            query, params, search_depth(params) if depth is None else depth, stages
        )
        stages.timings_ms["total"] = round((time.perf_counter() - started) * 1000, 3)
        return Retrieval(lists=lists, timings_ms=stages.timings_ms)

    def search(self, query: str, params: SearchParams | None = None) -> SearchResult:
        params = params or SearchParams()
        stages = Stages()
        started = time.perf_counter()
        lists = self._retrieve(query, params, search_depth(params), stages)
        if params.mode == "hybrid":
            with stages.stage("fuse"):
                hits = rrf(lists, k=params.rrf_k)
        else:
            hits = lists[params.mode]
        hits = rerank_hits(self.reranker, query, hits, params, stages)
        if params.group_by_doc:
            hits = dedupe_docs(hits)
        stages.timings_ms["total"] = round((time.perf_counter() - started) * 1000, 3)
        SEARCHES.labels(mode=params.mode, rerank=str(params.rerank).lower()).inc()
        page = hits[params.offset : params.offset + params.k]
        return SearchResult(hits=page, timings_ms=stages.timings_ms)


def embedding_model(collection: Collection, settings) -> str:
    """The model a collection was embedded with; its queries need the same."""
    from semsearch.collection import read_json

    manifest = read_json(collection.embeddings_json) or {}
    return manifest.get("model", settings.embed_model)


def load_query_embedder(model: str, settings) -> Embedder:
    from semsearch.embed import load_embedder

    backend = "hash" if model.startswith("hash-") else settings.query_embed_backend
    return load_embedder(
        model,
        backend=backend,
        device=settings.embed_device,
        batch_size=settings.embed_batch_size,
        threads=settings.query_threads,
    )


def load_query_reranker(settings) -> Reranker:
    from semsearch.rerank import load_reranker

    return load_reranker(
        settings.rerank_model,
        backend=settings.rerank_backend,
        device=settings.embed_device,
        threads=settings.query_threads,
    )


def open_engine(
    collection: Collection,
    *,
    settings=None,
    rerank: bool = False,
    with_vectors: bool = True,
) -> SearchEngine:
    """An engine with the embedder the collection was embedded with."""
    from semsearch.config import get_settings

    settings = settings or get_settings()
    embedder = None
    if with_vectors:
        embedder = load_query_embedder(embedding_model(collection, settings), settings)
    reranker = load_query_reranker(settings) if rerank else None
    return SearchEngine(collection, embedder, reranker)
