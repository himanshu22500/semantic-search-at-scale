"""ANN recall against exact search, and what the index costs in latency.

The ground truth is an exact nearest-neighbour search done by brute force in
numpy over the float16 embedding shards (the same vectors LanceDB stores as
float32), never by the index under test. Shards are streamed and scored in
row blocks against blocks of queries with a running top k per query, so memory
stays well under 1.5 GB whatever the collection size.

Recall@k is the overlap of the ANN top k with the exact top k
(``overlap_at_k``), with one correction: when several chunks tie for the k-th
place (duplicate passages, or texts the query shares nothing with), any of them
is a correct answer, so a returned chunk that ties the k-th exact score counts.
The plain overlap is reported next to it as ``recall@k_strict``.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from semsearch.bench.common import (
    latency_summary,
    load_queries,
    metadata,
    seeded_sample,
)
from semsearch.collection import Collection, read_json
from semsearch.metrics import overlap_at_k
from semsearch.search import SearchEngine, open_engine
from semsearch.vector_index import (
    INDEX_TYPES,
    TABLE,
    VectorIndex,
    create_ann_index,
    open_table,
)

# Exact scores closer than this to the k-th best count as a tie (cosine; far
# below the ~1e-3 error of the float16 vectors themselves).
TIE_EPS = 1e-5
FLAT_SCAN_QUERIES = 50
QUANTILES = (50, 95, 99)


def _shards(collection: Collection) -> list[tuple[str, int]]:
    manifest = read_json(collection.chunks_json)
    if not manifest:
        raise FileNotFoundError(f"{collection.name}: no chunks; run ingest first")
    return [(s["name"], int(s["n"])) for s in manifest["shards"]]


def _normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def pseudo_queries(collection: Collection, n: int, seed: int) -> list[str]:
    """The first 8-12 words of ``n`` chunks sampled at random (seeded), for
    collections with too few real queries. Only the shards holding a sampled
    chunk are read, and only their text column."""
    shards = _shards(collection)
    total = sum(size for _, size in shards)
    rng = random.Random(seed)
    picks = sorted(rng.sample(range(total), min(n, total)))
    lengths = [rng.randint(8, 12) for _ in picks]
    out: list[str] = []
    start = 0
    i = 0
    for name, size in shards:
        rows: list[int] = []
        while i < len(picks) and picks[i] < start + size:
            rows.append(i)
            i += 1
        if rows:
            texts = (
                pq.read_table(collection.chunk_shard(name), columns=["text"])
                .column("text")
                .take([picks[j] - start for j in rows])
                .to_pylist()
            )
            for j, text in zip(rows, texts, strict=True):
                words = (text or "").split()[: lengths[j]]
                if words:
                    out.append(" ".join(words))
        start += size
    return out


def _merge_topk(
    best_scores: np.ndarray,
    best_ids: np.ndarray,
    scores: np.ndarray,
    base: int,
    k: int,
) -> None:
    """Fold a (queries, rows) score block, whose first row is chunk ``base``,
    into the running top k (updated in place)."""
    m = scores.shape[1]
    if m > k:
        part = np.argpartition(scores, m - k, axis=1)[:, m - k :]
        block_scores = np.take_along_axis(scores, part, axis=1)
        block_ids = part.astype(np.int64) + base
    else:
        block_scores = scores
        block_ids = np.broadcast_to(
            np.arange(base, base + m, dtype=np.int64), scores.shape
        )
    all_scores = np.concatenate([best_scores, block_scores], axis=1)
    all_ids = np.concatenate([best_ids, block_ids], axis=1)
    keep = np.argpartition(all_scores, all_scores.shape[1] - k, axis=1)[:, -k:]
    best_scores[...] = np.take_along_axis(all_scores, keep, axis=1)
    best_ids[...] = np.take_along_axis(all_ids, keep, axis=1)


def exact_topk(
    collection: Collection,
    queries: np.ndarray,
    k: int,
    *,
    block_rows: int = 65_536,
    block_queries: int = 256,
    progress: Callable[[str], Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine top k of each query over every embedding row, by brute force.

    Returns ``(chunk_ids, scores)``, each ``(n_queries, min(k, rows))``, best
    first. Row ``i`` of the concatenated shards is chunk ``i``; that is checked
    on the first shard. Peak memory is about ``block_rows × dim × 4`` bytes for
    the row block plus ``block_queries × block_rows × 12`` for the scores and
    the partition, about 0.5 GB at the defaults with 1024-d vectors.
    """
    q = _normalise(queries)
    total = sum(size for _, size in _shards(collection))
    k = min(k, total)
    n = len(q)
    best_scores = np.full((n, k), -np.inf, dtype=np.float32)
    best_ids = np.full((n, k), -1, dtype=np.int64)
    if n == 0 or k == 0:
        return best_ids, best_scores
    offset = 0
    every = max(1, total // 10)
    next_report = every
    for shard_no, shard in enumerate(collection.iter_embeddings()):
        if shard_no == 0:
            first = next(collection.iter_chunks(["chunk_id"])).column("chunk_id")
            ids = first.to_numpy()
            if len(ids) != len(shard) or not np.array_equal(ids, np.arange(len(ids))):
                raise RuntimeError(
                    f"{collection.name}: chunk ids are not row numbers; "
                    "the brute-force ground truth cannot map rows to chunks"
                )
        if shard.shape[1] != q.shape[1]:
            raise ValueError(
                f"query dim {q.shape[1]} != embedding dim {shard.shape[1]}"
            )
        for start in range(0, len(shard), block_rows):
            rows = _normalise(shard[start : start + block_rows])
            for qs in range(0, n, block_queries):
                scores = q[qs : qs + block_queries] @ rows.T
                _merge_topk(
                    best_scores[qs : qs + block_queries],
                    best_ids[qs : qs + block_queries],
                    scores,
                    offset + start,
                    k,
                )
        offset += len(shard)
        if progress and offset >= next_report and offset < total:
            progress(f"  exact: {offset:,}/{total:,} rows")
            next_report += every
    order = np.argsort(-best_scores, axis=1, kind="stable")
    return (
        np.take_along_axis(best_ids, order, axis=1),
        np.take_along_axis(best_scores, order, axis=1),
    )


class _RowLookup:
    """Exact scores of any chunk against the queries, read straight from the
    embedding shards (memory-mapped, so only the rows asked for are read)."""

    def __init__(self, collection: Collection, queries: np.ndarray) -> None:
        self.collection = collection
        self.queries = _normalise(queries)
        shards = _shards(collection)
        self.names = [name for name, _ in shards]
        self.starts = np.cumsum([0] + [size for _, size in shards])[:-1]
        self.vectors: dict[int, np.ndarray] = {}

    def fetch(self, ids: Iterable[int]) -> None:
        missing = np.array(sorted(set(ids) - self.vectors.keys()), dtype=np.int64)
        if not len(missing):
            return
        shard_of = np.searchsorted(self.starts, missing, side="right") - 1
        for shard in np.unique(shard_of):
            wanted = missing[shard_of == shard]
            emb = np.load(
                self.collection.emb_shard(self.names[int(shard)]), mmap_mode="r"
            )
            rows = _normalise(emb[wanted - self.starts[int(shard)]])
            for chunk_id, row in zip(wanted.tolist(), rows, strict=True):
                self.vectors[chunk_id] = row

    def scores(self, query: int, ids: Sequence[int]) -> list[float]:
        self.fetch(ids)
        return [float(self.vectors[i] @ self.queries[query]) for i in ids]


def tie_aware_recall(
    approx_ids: Sequence[int],
    approx_scores: Sequence[float],
    exact_ids: Sequence[int],
    exact_scores: Sequence[float],
    k: int,
    eps: float = TIE_EPS,
) -> float:
    """``overlap_at_k`` against the exact top k, where a returned chunk whose
    exact score ties the k-th best stands in for a tied chunk it displaced."""
    truth = [int(i) for i in exact_ids[:k]]
    if not truth:
        return 1.0
    kth = float(exact_scores[len(truth) - 1])
    returned = [int(i) for i in approx_ids[:k]]
    truth_set, returned_set = set(truth), set(returned)
    extras = [
        i
        for i, s in zip(returned, approx_scores, strict=False)
        if i not in truth_set and s >= kth - eps
    ]
    swappable = [
        pos
        for pos, (i, s) in enumerate(zip(truth, exact_scores, strict=False))
        if i not in returned_set and s <= kth + eps
    ]
    for pos, extra in zip(swappable, extras, strict=False):
        truth[pos] = extra
    return overlap_at_k(returned, truth, k)


def _measure(
    vector: VectorIndex,
    qvecs: np.ndarray,
    k: int,
    **search: Any,
) -> tuple[list[list[int]], list[float]]:
    """Run every query through the index; returns the ids and latencies (ms).
    Only the search call is timed, after one untimed warm-up query."""
    vector.search(qvecs[0], k, columns=("chunk_id",), **search)
    ids: list[list[int]] = []
    latencies: list[float] = []
    for qvec in qvecs:
        started = time.perf_counter()
        hits = vector.search(qvec, k, columns=("chunk_id",), **search)
        latencies.append((time.perf_counter() - started) * 1000)
        ids.append([h.chunk_id for h in hits])
    return ids, latencies


def _recalls(
    lookup: _RowLookup,
    found: list[list[int]],
    truth_ids: np.ndarray,
    truth_scores: np.ndarray,
    k: int,
) -> tuple[float, float]:
    tied, strict = [], []
    for qi, ids in enumerate(found):
        exact = truth_ids[qi].tolist()
        tied.append(
            tie_aware_recall(
                ids, lookup.scores(qi, ids), exact, truth_scores[qi].tolist(), k
            )
        )
        strict.append(overlap_at_k(ids, exact, k))
    n = len(found) or 1
    return round(sum(tied) / n, 4), round(sum(strict) / n, 4)


def _vector_index_bytes(collection: Collection) -> int | None:
    """Size on disk of the table's vector index (0 without one)."""
    for index in open_table(collection).list_indices():
        if list(getattr(index, "columns", [])) != ["vector"]:
            continue
        size = getattr(index, "size_bytes", None)
        if size is None:  # older LanceDB: measure the index's own folder
            folder = (
                collection.lance_dir
                / f"{TABLE}.lance"
                / "_indices"
                / str(getattr(index, "index_uuid", ""))
            )
            if not folder.is_dir():
                return None
            size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
        return int(size)
    return 0


def _drop_vector_index(collection: Collection) -> None:
    table = open_table(collection)
    for index in table.list_indices():
        if list(getattr(index, "columns", [])) == ["vector"]:
            table.drop_index(index.name)


def _check_ground_truth(collection: Collection) -> tuple[dict, int]:
    """The shards must hold exactly what the LanceDB table holds."""
    emb = read_json(collection.embeddings_json) or {}
    if not emb.get("complete"):
        raise RuntimeError(f"{collection.name}: embeddings are incomplete")
    vec = read_json(collection.vector_json)
    if not vec:
        raise RuntimeError(f"{collection.name}: no vector index; run `semsearch index`")
    rows = sum(size for _, size in _shards(collection))
    table_rows = int(open_table(collection).count_rows())
    if "updated_at" in vec or table_rows != rows:
        raise RuntimeError(
            f"{collection.name}: the vector table ({table_rows:,} rows) was changed "
            f"by upserts or deletes since it was built from the embedding shards "
            f"({rows:,} rows), so they are no ground truth for it. Benchmark a "
            f"collection as built (`semsearch index {collection.name}` rebuilds it "
            f"from the shards, dropping those updates)"
        )
    return vec, rows


def run_recall(
    collection: Collection,
    *,
    n_queries: int = 500,
    nprobes: Sequence[int] = (5, 10, 20, 40),
    refine: Sequence[int] = (1, 4),
    k: int = 10,
    index_types: Sequence[str] | None = None,
    seed: int = 13,
    engine: SearchEngine | None = None,
    progress: Callable[[str], Any] = print,
    flat_scan_queries: int = FLAT_SCAN_QUERIES,
) -> dict:
    """Sweep ``nprobes`` × ``refine`` on the current ANN index, or on each of
    ``index_types`` in turn (rebuilt for the sweep; the original index type
    and parameters from ``vector.json`` are rebuilt afterwards)."""
    original, rows = _check_ground_truth(collection)
    for index_type in index_types or ():
        if index_type not in INDEX_TYPES:
            raise ValueError(f"index type must be one of {INDEX_TYPES}")

    real: list[str] = []
    if collection.queries.exists():
        real = seeded_sample([t for _, t in load_queries(collection)], n_queries, seed)
    pseudo: list[str] = []
    if len(real) < n_queries:  # top up with pseudo-queries drawn from the chunks
        pseudo = pseudo_queries(collection, n_queries - len(real), seed)
    texts = real + pseudo
    if not texts:
        raise ValueError(f"{collection.name}: no queries and no chunks to sample")
    params = {
        "n_queries": n_queries,
        "nprobes": list(nprobes),
        "refine": list(refine),
        "k": k,
        "index_types": list(index_types) if index_types is not None else None,
        "flat_scan_queries": flat_scan_queries,
        "tie_eps": TIE_EPS,
    }

    owned = engine is None
    if engine is None:
        engine = open_engine(collection, rerank=False)
    if engine.embedder is None or engine.vector is None:
        raise ValueError("the recall benchmark needs an engine with vector search")
    try:
        qvecs = np.vstack(
            [
                np.asarray(
                    engine.embedder.embed_queries(texts[i : i + 256]), np.float32
                )
                for i in range(0, len(texts), 256)
            ]
        )
        progress(
            f"{len(texts):,} queries ({len(real):,} real, {len(pseudo):,} pseudo) "
            f"over {rows:,} rows"
        )
        started = time.perf_counter()
        truth_ids, truth_scores = exact_topk(collection, qvecs, k, progress=progress)
        numpy_seconds = time.perf_counter() - started
        progress(f"exact top-{k} by numpy brute force: {numpy_seconds:.1f}s")
        lookup = _RowLookup(collection, qvecs)

        # LanceDB's exact flat scan: the latency of search without an index
        n_flat = min(flat_scan_queries, len(texts))
        flat_ids, flat_lat = _measure(engine.vector, qvecs[:n_flat], k, exact=True)
        flat_recall, flat_strict = _recalls(
            lookup, flat_ids, truth_ids[:n_flat], truth_scores[:n_flat], k
        )
        flat_latency = latency_summary(flat_lat, QUANTILES)
        exact: dict[str, Any] = {
            "method": "numpy brute force, cosine, float16 shards cast to float32",
            "exact_numpy_seconds": round(numpy_seconds, 3),
            "numpy_ms_per_query": round(numpy_seconds * 1000 / len(texts), 3),
            "flat_scan_queries": n_flat,
            "flat_scan_latency_ms": flat_latency,
            f"flat_scan_recall@{k}": flat_recall,
            f"flat_scan_recall@{k}_strict": flat_strict,
        }
        progress(
            f"LanceDB flat scan: recall@{k} {flat_recall:.4f}, "
            f"p50 {flat_latency['p50']:.1f} ms"
        )

        results: list[dict] = []
        indexes: list[dict] = []

        def sweep(vector: VectorIndex, index_type: str) -> None:
            if index_type == "FLAT":
                grid: list[tuple[int | None, int | None]] = [(None, None)]
            else:
                grid = [(p, r) for p in nprobes for r in refine]
            for probes, factor in grid:
                search: dict[str, Any] = {}
                if probes is not None:
                    search = {"nprobes": probes, "refine_factor": factor}
                found, lat = _measure(vector, qvecs, k, **search)
                recall, strict = _recalls(lookup, found, truth_ids, truth_scores, k)
                latency = latency_summary(lat, QUANTILES)
                row = {
                    "index_type": index_type,
                    "nprobes": probes,
                    "refine_factor": factor,
                    f"recall@{k}": recall,
                    f"recall@{k}_strict": strict,
                    "latency_ms": latency,
                }
                results.append(row)
                progress(
                    f"{index_type} nprobes={probes} refine={factor}: "
                    f"recall@{k} {recall:.4f}  p50 {latency['p50']:.2f} ms  "
                    f"p95 {latency['p95']:.2f} ms"
                )

        current = str(original.get("index_type", "FLAT"))
        if index_types is None:
            indexes.append(
                {
                    "index_type": current,
                    "rebuilt": False,
                    "num_partitions": original.get("num_partitions"),
                    "num_sub_vectors": original.get("num_sub_vectors"),
                    "build_seconds": original.get("index_seconds"),
                    "index_bytes": _vector_index_bytes(collection),
                }
            )
            sweep(engine.vector, current)
        else:
            try:
                for index_type in index_types:
                    progress(f"building {index_type} ...")
                    built = create_ann_index(collection, index_type=index_type)
                    vector = VectorIndex(collection)
                    # vector.json still describes the original index: say what
                    # is really there now, or a FLAT manifest would bypass it
                    vector.manifest = {**vector.manifest, **built}
                    vector.has_ann = True
                    indexes.append(
                        {
                            "index_type": index_type,
                            "rebuilt": True,
                            "num_partitions": built.get("num_partitions"),
                            "num_sub_vectors": built.get("num_sub_vectors"),
                            "build_seconds": built.get("index_seconds"),
                            "index_bytes": _vector_index_bytes(collection),
                        }
                    )
                    sweep(vector, index_type)
            finally:
                progress(f"restoring the {current} index from vector.json ...")
                if current in INDEX_TYPES:
                    create_ann_index(
                        collection,
                        index_type=current,
                        num_partitions=original.get("num_partitions"),
                        num_sub_vectors=original.get("num_sub_vectors"),
                    )
                else:
                    _drop_vector_index(collection)
                engine.vector.refresh()
    finally:
        if owned:
            engine.close()

    return {
        "kind": "recall",
        "collection": collection.name,
        "rows": rows,
        "dim": int(qvecs.shape[1]),
        "k": k,
        "n_queries": len(texts),
        "queries": {"real": len(real), "pseudo": len(pseudo)},
        "params": params,
        "indexes": indexes,
        "results": results,
        "exact": exact,
        "metadata": metadata(seed=seed, params=params),
    }
