"""The vector index: LanceDB, embedded and on disk (see docs/decisions.md).

The table holds one row per chunk: its metadata, text, a content hash and the
float32 vector. It is the collection's system of record once built: incremental
upserts and deletes (``updates.py``) change it in place, and ``reindex``
rebuilds the BM25 index and the ANN index from it.

It is built by streaming the checkpointed embedding shards, so peak memory is
one shard, not the corpus. The ANN index is IVF_PQ by default: vectors are split
into ``num_partitions`` k-means cells and compressed to ``dim/8`` bytes each by
product quantization; a query scans the ``nprobes`` nearest cells and re-scores
``refine_factor × k`` candidates with the full vectors read from disk. Rows
added after the index was trained are searched exactly (a flat scan of the
unindexed tail) until ``optimize`` folds them in.
"""

from __future__ import annotations

import hashlib
import math
import shutil
import time
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime

import numpy as np
import pyarrow as pa

from semsearch.collection import (
    SCHEMA_VERSION,
    Collection,
    check_schema,
    read_json,
    write_json,
)
from semsearch.filters import Filters, to_sql
from semsearch.hits import FIELDS, Hit

TABLE = "chunks"
# Below this many rows a flat (exact) scan is fast enough, and k-means has too
# few points to train on: no ANN index is built.
MIN_ROWS_FOR_ANN = 5_000
INDEX_TYPES = ("IVF_PQ", "IVF_HNSW_SQ", "IVF_SQ", "IVF_RQ", "IVF_FLAT")
ROW_FIELDS = (*FIELDS, "content_hash")


def schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            ("chunk_id", pa.int64()),
            ("doc_id", pa.string()),
            ("chunk_no", pa.int32()),
            ("title", pa.string()),
            ("text", pa.string()),
            ("source", pa.string()),
            ("n_words", pa.int32()),
            ("content_hash", pa.string()),
            ("vector", pa.list_(pa.float32(), dim)),
        ]
    )


def content_hash(title: str, text: str, source: str) -> str:
    """Identity of a chunk's content: an upsert that changes nothing is a no-op,
    and an unchanged chunk of an edited document keeps its vector."""
    digest = hashlib.blake2b(digest_size=16)
    for part in (title, text, source):
        digest.update((part or "").encode())
        digest.update(b"\x00")
    return digest.hexdigest()


def rows_table(columns: dict[str, list], vectors: np.ndarray, dim: int) -> pa.Table:
    """A table in the index schema from plain columns and a vector matrix."""
    target = schema(dim)
    if "content_hash" not in columns:
        columns = dict(columns)
        columns["content_hash"] = [
            content_hash(t, x, s)
            for t, x, s in zip(
                columns["title"], columns["text"], columns["source"], strict=True
            )
        ]
    arrays = [pa.array(columns[name], target.field(name).type) for name in ROW_FIELDS]
    flat = pa.array(np.ascontiguousarray(vectors, dtype=np.float32).ravel())
    arrays.append(pa.FixedSizeListArray.from_arrays(flat, dim))
    return pa.Table.from_arrays(arrays, schema=target)


def _batches(collection: Collection, dim: int) -> Iterator[pa.RecordBatch]:
    for chunks, vectors in zip(
        collection.iter_chunks(list(FIELDS)), collection.iter_embeddings(), strict=True
    ):
        if chunks.num_rows != len(vectors):
            raise RuntimeError("chunk and embedding shards are out of step")
        table = rows_table(chunks.to_pydict(), np.asarray(vectors), dim)
        yield from table.to_batches(max_chunksize=8192)


def default_partitions(n: int) -> int:
    return max(1, int(math.sqrt(n)))


def open_table(collection: Collection):
    import lancedb

    return lancedb.connect(str(collection.lance_dir)).open_table(TABLE)


def build(
    collection: Collection,
    *,
    index_type: str = "IVF_RQ",
    num_partitions: int | None = None,
    num_sub_vectors: int | None = None,
    force_ann: bool = False,
) -> dict:
    """(Re)build the LanceDB table from the embedding shards, then its indexes."""
    import lancedb

    emb = read_json(collection.embeddings_json)
    if not emb or not emb.get("complete"):
        raise RuntimeError(
            f"{collection.name}: embeddings are incomplete; run `semsearch ingest`"
        )
    dim = int(emb["dim"])
    if collection.lance_dir.exists():
        shutil.rmtree(collection.lance_dir)
    db = lancedb.connect(str(collection.lance_dir))
    started = time.perf_counter()
    table = db.create_table(TABLE, data=_batches(collection, dim), schema=schema(dim))
    load_seconds = time.perf_counter() - started
    n = table.count_rows()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "rows": n,
        "next_chunk_id": n,
        "dim": dim,
        "model": emb["model"],
        "load_seconds": round(load_seconds, 2),
        "index_type": "FLAT",
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    started = time.perf_counter()
    table.create_scalar_index("doc_id", replace=True)  # upserts look docs up by id
    manifest["scalar_index_seconds"] = round(time.perf_counter() - started, 2)
    if n >= MIN_ROWS_FOR_ANN or force_ann:
        manifest.update(
            create_ann_index(
                collection,
                index_type=index_type,
                num_partitions=num_partitions,
                num_sub_vectors=num_sub_vectors,
            )
        )
    manifest["disk_bytes"] = dir_size(collection.lance_dir)
    write_json(collection.vector_json, manifest)
    return manifest


def create_ann_index(
    collection: Collection,
    *,
    index_type: str = "IVF_RQ",
    num_partitions: int | None = None,
    num_sub_vectors: int | None = None,
) -> dict:
    """Build (or replace) the ANN index on an existing table."""
    if index_type not in INDEX_TYPES:
        raise ValueError(f"index_type must be one of {INDEX_TYPES}")
    table = open_table(collection)
    n = table.count_rows()
    dim = int(table.schema.field("vector").type.list_size)
    params: dict = {
        "index_type": index_type,
        "num_partitions": num_partitions or default_partitions(n),
    }
    if index_type == "IVF_PQ":
        params["num_sub_vectors"] = num_sub_vectors or max(1, dim // 8)
    started = time.perf_counter()
    table.create_index(metric="cosine", replace=True, **params)
    params["index_seconds"] = round(time.perf_counter() - started, 2)
    return params


def dir_size(path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


class VectorIndex:
    def __init__(self, collection: Collection) -> None:
        self.collection = collection
        self.manifest = read_json(collection.vector_json) or {}
        check_schema(self.manifest, "vector", collection.name)
        self.table = open_table(collection)
        self.has_ann = self.manifest.get("index_type", "FLAT") != "FLAT"

    def refresh(self) -> None:
        """See writes made since the table was opened (upserts, deletes)."""
        self.table.checkout_latest()
        self.manifest = read_json(self.collection.vector_json) or {}

    def count(self) -> int:
        return int(self.table.count_rows())

    def search(
        self,
        vector: np.ndarray,
        k: int = 10,
        *,
        filters: Filters | None = None,
        nprobes: int = 80,
        refine_factor: int | None = 4,
        exact: bool = False,
        columns: Sequence[str] = FIELDS,
    ) -> list[Hit]:
        query = (
            self.table.search(np.asarray(vector, dtype=np.float32))
            .metric("cosine")
            .limit(k)
            # ask for the distance explicitly: LanceDB stops adding it by default
            .select([*columns, "_distance"])
        )
        if exact or not self.has_ann:
            query = query.bypass_vector_index()
        else:
            query = query.nprobes(nprobes)
            if refine_factor:
                query = query.refine_factor(refine_factor)
        where = to_sql(filters)
        if where:
            query = query.where(where, prefilter=True)
        rows = query.to_arrow().to_pylist()
        hits = []
        for rank, row in enumerate(rows, start=1):
            similarity = 1.0 - float(row.get("_distance", 0.0))
            hits.append(
                Hit(
                    chunk_id=int(row["chunk_id"]),
                    doc_id=str(row.get("doc_id", "")),
                    chunk_no=int(row.get("chunk_no") or 0),
                    title=row.get("title") or "",
                    text=row.get("text") or "",
                    source=row.get("source") or "",
                    n_words=int(row.get("n_words") or 0),
                    score=similarity,
                    ranks={"vector": rank},
                    scores={"vector": similarity},
                )
            )
        return hits
