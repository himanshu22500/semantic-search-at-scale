"""Ingestion numbers, read from the manifests the pipeline already writes.

Nothing is re-run: ``chunks.json``, ``embeddings.json``, ``vector.json`` and
``bm25.json`` hold the timings of the real ingestion, measured shard by shard
while it ran. Throughput counts only the shards embedded in this collection;
shards hard-linked from another collection were measured there.
"""

from __future__ import annotations

from typing import Any

from semsearch.bench.common import metadata
from semsearch.collection import Collection, read_json


def _rate(n: float, seconds: float) -> float:
    return round(n / seconds, 1) if seconds else 0.0


def _embedding_summary(emb: dict, chunks: dict) -> dict[str, Any]:
    shards = list((emb.get("shards") or {}).values())
    own = [s for s in shards if "reused_from" not in s]
    reused = [s for s in shards if "reused_from" in s]
    n_own = sum(int(s["n"]) for s in own)
    model_seconds = sum(float(s["seconds"]) for s in own)
    wall_seconds = sum(float(s.get("wall", s["seconds"])) for s in own)
    n_chunks = chunks.get("n_chunks") or n_own
    n_docs = chunks.get("n_docs") or n_own
    # documents/s counts source documents, pro rata for the shards embedded here
    docs = n_docs * (n_own / n_chunks) if n_chunks else 0.0
    return {
        "model": emb.get("model"),
        "dim": emb.get("dim"),
        "dtype": emb.get("dtype"),
        "backend": emb.get("backend"),
        "device": emb.get("device"),
        "batch_size": emb.get("batch_size"),
        "complete": bool(emb.get("complete")),
        "shards_embedded": len(own),
        "shards_reused": len(reused),
        "reused_from": sorted({str(s["reused_from"]) for s in reused}),
        "chunks_embedded": n_own,
        "chunks_reused": sum(int(s["n"]) for s in reused),
        "embed_seconds": round(model_seconds, 3),
        "chunks_per_sec": _rate(n_own, model_seconds),
        "docs_per_sec": _rate(docs, model_seconds),
        "wall_seconds": round(wall_seconds, 3),
        "wall_chunks_per_sec": _rate(n_own, wall_seconds),
        "wall_docs_per_sec": _rate(docs, wall_seconds),
    }


def _vector_summary(vec: dict) -> dict[str, Any]:
    disk = vec.get("disk_bytes")
    return {
        "rows": vec.get("rows"),
        "index_type": vec.get("index_type"),
        "num_partitions": vec.get("num_partitions"),
        "num_sub_vectors": vec.get("num_sub_vectors"),
        "load_seconds": vec.get("load_seconds"),
        "index_seconds": vec.get("index_seconds", 0.0),
        "scalar_index_seconds": vec.get("scalar_index_seconds"),
        "disk_bytes": disk,
        "disk_mib": round(disk / 2**20, 1) if disk is not None else None,
        "updated_after_build": "updated_at" in vec,
    }


def _bm25_summary(bm: dict) -> dict[str, Any]:
    disk = bm.get("disk_bytes")
    return {
        "chunks": bm.get("docs"),
        "seconds": bm.get("seconds"),
        "chunks_per_sec": bm.get("docs_per_sec"),
        "disk_bytes": disk,
        "disk_mib": round(disk / 2**20, 1) if disk is not None else None,
    }


def ingest_report(collection: Collection) -> dict:
    """Summarise a collection's ingestion: chunking, embedding, both indexes."""
    chunks = read_json(collection.chunks_json)
    if not chunks:
        raise FileNotFoundError(
            f"{collection.name}: no chunks.json; run `semsearch ingest "
            f"{collection.name}` first"
        )
    emb = read_json(collection.embeddings_json)
    vec = read_json(collection.vector_json)
    bm = read_json(collection.bm25_json)
    params = chunks.get("params") or {}
    summary: dict[str, Any] = {
        "docs": chunks.get("n_docs"),
        "chunks": chunks.get("n_chunks"),
        "shards": len(chunks.get("shards", [])),
        "chunk_words": params.get("chunk_words"),
        "chunk_overlap": params.get("chunk_overlap"),
        "shard_size": params.get("shard_size"),
        "chunk_seconds": chunks.get("seconds"),
        "embedding": _embedding_summary(emb, chunks) if emb else None,
        "vector_index": _vector_summary(vec) if vec else None,
        "bm25": _bm25_summary(bm) if bm else None,
        # where the embedding ran: the machine the throughput was measured on
        "hardware": (emb or {}).get("hardware"),
    }
    return {
        "kind": "ingest",
        "collection": collection.name,
        "summary": summary,
        "metadata": metadata(),
    }
