"""Incremental updates: upsert and delete documents in a live collection, and
the reindex path.

Once built, the LanceDB table is the system of record (text, metadata, content
hash and vector for every chunk). The BM25 index is derived from it.

- ``upsert_documents`` is idempotent: a document whose chunks all hash the same
  as what's stored is skipped, and an unchanged chunk of an edited document
  keeps its stored vector instead of being embedded again. Changed documents
  have their old chunks deleted and new ones added, in both indexes.
- ``delete_documents`` removes every chunk of the given documents.
- ``reindex`` migrates the table schema if needed, rebuilds the BM25 index from
  the table, retrains the ANN index over all rows, and compacts.

Writes are applied to LanceDB first, then tantivy. Both are atomic per call; if
the process dies between them, ``reindex`` rebuilds BM25 from the table.
Callers serialise writers (the API holds a lock); readers see a write after
``SearchEngine.refresh()``.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from semsearch import bm25
from semsearch.collection import SCHEMA_VERSION, Collection, read_json, write_json
from semsearch.config import Settings, get_settings
from semsearch.embed import Embedder
from semsearch.filters import _sql_str
from semsearch.hits import FIELDS
from semsearch.text import chunk_document, embedding_input
from semsearch.vector_index import (
    INDEX_TYPES,
    MIN_ROWS_FOR_ANN,
    content_hash,
    create_ann_index,
    dir_size,
    open_table,
    rows_table,
)

# Docs per `IN (...)` lookup: keeps each LanceDB filter expression small.
_LOOKUP_BATCH = 500


def _in(column: str, values: Sequence[str]) -> str:
    return f"{column} IN ({', '.join(_sql_str(v) for v in values)})"


def _existing(table, doc_ids: Sequence[str], columns: list[str]) -> pa.Table:
    """Stored chunk rows of ``doc_ids`` (uses the doc_id scalar index)."""
    parts = []
    for start in range(0, len(doc_ids), _LOOKUP_BATCH):
        batch = doc_ids[start : start + _LOOKUP_BATCH]
        parts.append(
            table.search().where(_in("doc_id", batch)).select(columns).limit(None)
        )
    tables = [p.to_arrow() for p in parts]
    if not tables:
        return pa.table({c: [] for c in columns})
    return pa.concat_tables(tables)


def _bm25_writer(collection: Collection):
    import tantivy

    index = tantivy.Index.open(str(collection.bm25_dir))
    return index.writer(heap_size=64_000_000, num_threads=1)


def _touch_manifests(collection: Collection, table, **changes: Any) -> None:
    now = datetime.now(UTC).isoformat(timespec="seconds")
    vector = read_json(collection.vector_json) or {}
    vector.update(changes)
    vector["rows"] = int(table.count_rows())
    vector["updated_at"] = now
    write_json(collection.vector_json, vector)
    manifest = read_json(collection.bm25_json) or {}
    manifest["docs"] = vector["rows"]
    manifest["updated_at"] = now
    write_json(collection.bm25_json, manifest)


def upsert_documents(
    collection: Collection,
    docs: Sequence[dict],
    embedder: Embedder | None,
    *,
    settings: Settings | None = None,
) -> dict:
    """Insert or replace documents (``doc_id``, ``text``, optional ``title`` and
    ``source``). Returns counts of what changed."""
    if embedder is None:
        raise ValueError("upserts need an embedder")
    settings = settings or get_settings()
    started = time.perf_counter()
    table = open_table(collection)
    vector_manifest = read_json(collection.vector_json) or {}
    if vector_manifest.get("model") and vector_manifest["model"] != embedder.name:
        raise ValueError(
            f"{collection.name} is embedded with {vector_manifest['model']}, "
            f"not {embedder.name}"
        )

    # The new chunks of every document, keyed by doc_id (the last copy of a
    # doc_id sent twice in one call wins).
    incoming: dict[str, list[dict]] = {}
    for doc in docs:
        doc_id = str(doc.get("doc_id") or "").strip()
        if not doc_id:
            raise ValueError("every document needs a doc_id")
        source = str(doc.get("source") or collection.name)
        chunks = [
            {
                "doc_id": c.doc_id,
                "chunk_no": c.chunk_no,
                "title": c.title,
                "text": c.text,
                "source": source,
                "n_words": c.n_words,
                "content_hash": content_hash(c.title, c.text, source),
            }
            for c in chunk_document(
                doc_id,
                doc.get("title"),
                doc.get("text"),
                size=settings.chunk_words,
                overlap=settings.chunk_overlap,
            )
        ]
        if not chunks:
            raise ValueError(f"document {doc_id!r} has no text or title")
        incoming[doc_id] = chunks

    stored = _existing(
        table,
        list(incoming),
        ["doc_id", "chunk_no", "content_hash", "vector"],
    ).to_pydict()
    old_hashes: dict[str, list[tuple[int, str]]] = {}
    old_vectors: dict[str, Any] = {}
    for doc_id, chunk_no, digest, vector in zip(
        stored["doc_id"],
        stored["chunk_no"],
        stored["content_hash"],
        stored["vector"],
        strict=True,
    ):
        old_hashes.setdefault(doc_id, []).append((chunk_no, digest))
        old_vectors[digest] = vector

    changed = {
        doc_id: chunks
        for doc_id, chunks in incoming.items()
        if [c["content_hash"] for c in chunks]
        != [h for _, h in sorted(old_hashes.get(doc_id, []))]
    }
    result: dict[str, float] = {
        "upserted": len(changed),
        "unchanged": len(incoming) - len(changed),
        "chunks_added": 0,
        "chunks_deleted": 0,
        "chunks_embedded": 0,
    }
    if not changed:
        result["seconds"] = round(time.perf_counter() - started, 4)
        return result

    rows = [c for chunks in changed.values() for c in chunks]
    # Embed only chunks whose content isn't stored already.
    todo = [i for i, c in enumerate(rows) if c["content_hash"] not in old_vectors]
    vectors = np.zeros((len(rows), embedder.dim), dtype=np.float32)
    if todo:
        fresh = embedder.embed_documents(
            [embedding_input(rows[i]["title"], rows[i]["text"]) for i in todo]
        )
        vectors[todo] = fresh
    for i, row in enumerate(rows):
        if row["content_hash"] in old_vectors:
            vectors[i] = np.asarray(old_vectors[row["content_hash"]], np.float32)
    next_id = int(vector_manifest.get("next_chunk_id", table.count_rows()))
    columns: dict[str, list] = {name: [] for name in (*FIELDS, "content_hash")}
    for offset, row in enumerate(rows):
        columns["chunk_id"].append(next_id + offset)
        for name in (*FIELDS[1:], "content_hash"):
            columns[name].append(row[name])
    new_rows = rows_table(columns, vectors, embedder.dim)

    replaced = [d for d in changed if d in old_hashes]
    deleted = sum(len(old_hashes[d]) for d in replaced)
    for start in range(0, len(replaced), _LOOKUP_BATCH):
        table.delete(_in("doc_id", replaced[start : start + _LOOKUP_BATCH]))
    table.add(new_rows)

    writer = _bm25_writer(collection)
    for doc_id in changed:
        writer.delete_documents_by_term("doc_id", doc_id)
    bm25.add_rows(writer, [new_rows.select(list(FIELDS))])
    writer.commit()
    writer.wait_merging_threads()

    _touch_manifests(collection, table, next_chunk_id=next_id + len(rows))
    result.update(
        chunks_added=len(rows),
        chunks_deleted=deleted,
        chunks_embedded=len(todo),
        seconds=round(time.perf_counter() - started, 4),
    )
    return result


def delete_documents(collection: Collection, doc_ids: Sequence[str]) -> dict:
    """Remove every chunk of ``doc_ids`` from both indexes."""
    started = time.perf_counter()
    doc_ids = list(dict.fromkeys(str(d) for d in doc_ids if str(d).strip()))
    table = open_table(collection)
    stored = _existing(table, doc_ids, ["doc_id"]).column("doc_id").to_pylist()
    found = sorted(set(stored))
    for start in range(0, len(found), _LOOKUP_BATCH):
        table.delete(_in("doc_id", found[start : start + _LOOKUP_BATCH]))
    if found:
        writer = _bm25_writer(collection)
        for doc_id in found:
            writer.delete_documents_by_term("doc_id", doc_id)
        writer.commit()
        writer.wait_merging_threads()
        _touch_manifests(collection, table)
    return {
        "deleted_docs": len(found),
        "missing_docs": len(doc_ids) - len(found),
        "chunks_deleted": len(stored),
        "seconds": round(time.perf_counter() - started, 4),
    }


def _table_rows(table, batch_size: int = 16384) -> Iterator[pa.Table]:
    """Every row of the table without its vectors, in batches."""
    dataset = table.to_lance()
    for batch in dataset.to_batches(columns=list(FIELDS), batch_size=batch_size):
        yield pa.Table.from_batches([batch])


def reindex(
    collection: Collection,
    *,
    index_type: str | None = None,
    bm25_only: bool = False,
) -> dict:
    """Rebuild every derived structure from the LanceDB table.

    1. Schema migration: add columns this version needs (``content_hash``).
    2. BM25: rebuilt from the table's rows, so it matches after any updates.
    3. ANN: retrained over all rows (folds in rows added since it was built).
    4. Compaction: merges the small fragments that updates leave behind.
    """
    report: dict[str, Any] = {}
    table = open_table(collection)
    vector_manifest = read_json(collection.vector_json) or {}
    started = time.perf_counter()
    if "content_hash" not in table.schema.names:
        # An old table: an empty hash makes the next upsert of each doc re-embed.
        table.add_columns({"content_hash": "CAST('' AS STRING)"})
        report["migrated"] = ["content_hash"]
    report["migrate_seconds"] = round(time.perf_counter() - started, 2)

    started = time.perf_counter()
    bm25.build(collection, rows=_table_rows(table))
    report["bm25_seconds"] = round(time.perf_counter() - started, 2)
    if not bm25_only:
        n = int(table.count_rows())
        kind = index_type or vector_manifest.get("index_type", "IVF_PQ")
        if kind == "FLAT" and n >= MIN_ROWS_FOR_ANN:
            kind = "IVF_PQ"
        if kind in INDEX_TYPES:
            vector_manifest.update(create_ann_index(collection, index_type=kind))
        started = time.perf_counter()
        table.create_scalar_index("doc_id", replace=True)
        table.optimize()
        report["optimize_seconds"] = round(time.perf_counter() - started, 2)
    vector_manifest.update(
        schema_version=SCHEMA_VERSION,
        rows=int(table.count_rows()),
        disk_bytes=dir_size(collection.lance_dir),
        reindexed_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    if "next_chunk_id" not in vector_manifest:
        ids = table.to_lance().to_table(columns=["chunk_id"]).column("chunk_id")
        vector_manifest["next_chunk_id"] = int(pc.max(ids).as_py() or -1) + 1
    write_json(collection.vector_json, vector_manifest)
    report.update(rows=vector_manifest["rows"], schema_version=SCHEMA_VERSION)
    return report
