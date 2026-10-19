"""The vector index: LanceDB, embedded and on disk (see docs/decisions.md).

The table holds one row per chunk: its metadata, text and float32 vector. It is
built by streaming the checkpointed embedding shards, so peak memory is one
shard, not the corpus. The ANN index is IVF_PQ by default: vectors are split
into ``num_partitions`` k-means cells and compressed to ``dim/8`` bytes each by
product quantization; a query scans the ``nprobes`` nearest cells and re-scores
``refine_factor × k`` candidates with the full vectors read from disk.
"""

from __future__ import annotations

import math
import shutil
import time
from collections.abc import Iterator

import numpy as np
import pyarrow as pa

from semsearch.collection import Collection, read_json, write_json
from semsearch.filters import Filters, to_sql
from semsearch.hits import FIELDS, Hit

TABLE = "chunks"
# Below this many rows a flat (exact) scan is fast enough, and k-means has too
# few points to train on: no ANN index is built.
MIN_ROWS_FOR_ANN = 5_000
INDEX_TYPES = ("IVF_PQ", "IVF_HNSW_SQ", "IVF_SQ", "IVF_RQ", "IVF_FLAT")


def _schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            ("chunk_id", pa.int64()),
            ("doc_id", pa.string()),
            ("chunk_no", pa.int32()),
            ("title", pa.string()),
            ("text", pa.string()),
            ("source", pa.string()),
            ("n_words", pa.int32()),
            ("vector", pa.list_(pa.float32(), dim)),
        ]
    )


def _batches(collection: Collection, dim: int) -> Iterator[pa.RecordBatch]:
    schema = _schema(dim)
    for chunks, vectors in zip(
        collection.iter_chunks(list(FIELDS)), collection.iter_embeddings(), strict=True
    ):
        if chunks.num_rows != len(vectors):
            raise RuntimeError("chunk and embedding shards are out of step")
        flat = pa.array(np.asarray(vectors, dtype=np.float32).ravel())
        columns = [chunks.column(name).cast(schema.field(name).type) for name in FIELDS]
        columns.append(pa.FixedSizeListArray.from_arrays(flat, dim))
        table = pa.Table.from_arrays(columns, schema=schema)
        yield from table.to_batches(max_chunksize=8192)


def default_partitions(n: int) -> int:
    return max(1, int(math.sqrt(n)))


def build(
    collection: Collection,
    *,
    index_type: str = "IVF_PQ",
    num_partitions: int | None = None,
    num_sub_vectors: int | None = None,
    force_ann: bool = False,
) -> dict:
    """(Re)build the LanceDB table from the embedding shards, then its ANN index."""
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
    table = db.create_table(TABLE, data=_batches(collection, dim), schema=_schema(dim))
    load_seconds = time.perf_counter() - started
    n = table.count_rows()
    manifest = {
        "rows": n,
        "dim": dim,
        "model": emb["model"],
        "load_seconds": round(load_seconds, 2),
        "index_type": "FLAT",
    }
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
    index_type: str = "IVF_PQ",
    num_partitions: int | None = None,
    num_sub_vectors: int | None = None,
) -> dict:
    """Build (or replace) the ANN index on an existing table."""
    import lancedb

    if index_type not in INDEX_TYPES:
        raise ValueError(f"index_type must be one of {INDEX_TYPES}")
    table = lancedb.connect(str(collection.lance_dir)).open_table(TABLE)
    n = table.count_rows()
    dim = int(table.schema.field("vector").type.list_size)
    params: dict = {
        "index_type": index_type,
        "num_partitions": num_partitions or default_partitions(n),
    }
    if index_type in ("IVF_PQ",):
        params["num_sub_vectors"] = num_sub_vectors or max(1, dim // 8)
    started = time.perf_counter()
    table.create_index(metric="cosine", replace=True, **params)
    params["index_seconds"] = round(time.perf_counter() - started, 2)
    return params


def dir_size(path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


class VectorIndex:
    def __init__(self, collection: Collection) -> None:
        import lancedb

        self.collection = collection
        self.table = lancedb.connect(str(collection.lance_dir)).open_table(TABLE)
        self.manifest = read_json(collection.vector_json) or {}
        self.has_ann = self.manifest.get("index_type", "FLAT") != "FLAT"

    def search(
        self,
        vector: np.ndarray,
        k: int = 10,
        *,
        filters: Filters | None = None,
        nprobes: int = 20,
        refine_factor: int | None = 4,
        exact: bool = False,
        columns: tuple[str, ...] = FIELDS,
    ) -> list[Hit]:
        query = (
            self.table.search(np.asarray(vector, dtype=np.float32))
            .metric("cosine")
            .limit(k)
            .select(list(columns))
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
