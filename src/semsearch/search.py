"""The query path: BM25 and vector retrieval, RRF fusion, optional rerank.

``mode`` is ``bm25``, ``vector`` or ``hybrid``. Every response carries the time
each stage took, so latency can be broken down, not only totalled.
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
from semsearch.rerank import Reranker
from semsearch.vector_index import VectorIndex

MODES = ("bm25", "vector", "hybrid")


@dataclass
class SearchParams:
    k: int = 10
    mode: str = "hybrid"
    rerank: bool = False
    filters: Filters | None = None
    candidates: int = 100  # per retriever, before fusion
    rerank_depth: int = 50
    rrf_k: int = 60
    nprobes: int = 20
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


class _Timer:
    def __init__(self) -> None:
        self.timings: dict[str, float] = {}

    def __call__(self, name: str):
        timer = self

        class _Span:
            def __enter__(self):
                self.start = time.perf_counter()

            def __exit__(self, *exc):
                timer.timings[name] = round(
                    (time.perf_counter() - self.start) * 1000, 3
                )

        return _Span()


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

    def close(self) -> None:
        if self._pool:
            self._pool.shutdown(wait=False)

    def _vector_hits(self, query: str, params: SearchParams, depth: int, timer):
        if self.vector is None or self.embedder is None:
            raise RuntimeError("vector search needs an embedder")
        with timer("embed"):
            vector = self.embedder.embed_queries([query])[0]
        with timer("vector"):
            return self.vector.search(
                vector,
                depth,
                filters=params.filters,
                nprobes=params.nprobes,
                refine_factor=params.refine_factor,
                exact=params.exact,
            )

    def _bm25_hits(self, query: str, params: SearchParams, depth: int, timer):
        with timer("bm25"):
            return self.bm25.search(query, depth, filters=params.filters)

    def search(self, query: str, params: SearchParams | None = None) -> SearchResult:
        params = params or SearchParams()
        if params.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        timer = _Timer()
        started = time.perf_counter()
        # How deep each retriever goes: enough for fusion and the rerank stage,
        # and for k distinct documents when chunks are grouped.
        depth = max(params.k, params.candidates)
        if params.rerank:
            depth = max(depth, params.rerank_depth)

        if params.mode == "bm25":
            hits = self._bm25_hits(query, params, depth, timer)
        elif params.mode == "vector":
            hits = self._vector_hits(query, params, depth, timer)
        else:
            if self._pool:
                bm25_future = self._pool.submit(
                    self._bm25_hits, query, params, depth, timer
                )
                vector_hits = self._vector_hits(query, params, depth, timer)
                bm25_hits = bm25_future.result()
            else:
                bm25_hits = self._bm25_hits(query, params, depth, timer)
                vector_hits = self._vector_hits(query, params, depth, timer)
            with timer("fusion"):
                hits = rrf({"bm25": bm25_hits, "vector": vector_hits}, k=params.rrf_k)

        if params.rerank and self.reranker is not None and hits:
            with timer("rerank"):
                head = hits[: params.rerank_depth]
                scores = self.reranker.score(query, [h.text for h in head])
                for hit, score in zip(head, scores, strict=True):
                    hit.scores["rerank"] = score
                    hit.score = score
                head.sort(key=lambda h: -h.score)
                for rank, hit in enumerate(head, start=1):
                    hit.ranks["rerank"] = rank
                hits = head + hits[params.rerank_depth :]
        if params.group_by_doc:
            hits = dedupe_docs(hits)
        timer.timings["total"] = round((time.perf_counter() - started) * 1000, 3)
        return SearchResult(hits=hits[: params.k], timings_ms=timer.timings)


def open_engine(
    collection: Collection,
    *,
    settings=None,
    rerank: bool = False,
    with_vectors: bool = True,
) -> SearchEngine:
    """An engine with the embedder the collection was embedded with."""
    from semsearch.collection import read_json
    from semsearch.config import get_settings
    from semsearch.embed import load_embedder
    from semsearch.rerank import load_reranker

    settings = settings or get_settings()
    embedder = None
    if with_vectors:
        manifest = read_json(collection.embeddings_json) or {}
        model = manifest.get("model", settings.embed_model)
        backend = "hash" if model.startswith("hash-") else settings.embed_backend
        embedder = load_embedder(
            model,
            backend=backend,
            device=settings.embed_device,
            batch_size=settings.embed_batch_size,
            threads=settings.embed_threads,
        )
    reranker = None
    if rerank:
        reranker = load_reranker(
            settings.rerank_model,
            backend=settings.rerank_backend,
            device=settings.embed_device,
            threads=settings.embed_threads,
        )
    return SearchEngine(collection, embedder, reranker)
