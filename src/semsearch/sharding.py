"""Routing documents to shards, and splitting a corpus into shard collections.

A sharded corpus is N ordinary collections, built and served like any other.
Each document belongs to exactly one of them, chosen from its ``doc_id`` alone::

    shard_for(doc_id, N) = jump_hash(blake2b_64(doc_id), N)

so the same document always lands on the same shard: when the corpus is split
(``semsearch build <name> --shard i/N``), and whenever a router later upserts
or deletes it. Jump consistent hashing (Lamping and Veach, 2014) needs no
lookup table, and when N grows to N + 1 it moves only the documents the new
shard takes, about 1/(N + 1) of them, where ``hash % N`` would move almost all.

Shard ``i`` of ``N`` of collection ``name`` is the collection
``<name>-shard-<i>-of-<N>``. Its ``shard.json`` records where it came from, so
a router can check that its shard map lists every shard in the right place.
"""

from __future__ import annotations

import hashlib
import os
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from semsearch.collection import Collection, read_json, write_json

# Recorded in every shard.json: a change to the routing function must not mix
# with shards split by the old one.
ROUTING = "jump-hash(blake2b-64(doc_id))"

_MASK64 = (1 << 64) - 1


def doc_key(doc_id: str) -> int:
    """A 64-bit hash of a document id, the same on every machine and run
    (Python's ``hash()`` is salted per process)."""
    digest = hashlib.blake2b(str(doc_id).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def jump_hash(key: int, buckets: int) -> int:
    """Jump consistent hash: the bucket in ``[0, buckets)`` for a 64-bit key."""
    if buckets < 1:
        raise ValueError("buckets must be >= 1")
    bucket, jump = -1, 0
    while jump < buckets:
        bucket = jump
        key = (key * 2862933555777941757 + 1) & _MASK64
        jump = int((bucket + 1) * ((1 << 31) / ((key >> 33) + 1)))
    return bucket


def shard_for(doc_id: str, count: int) -> int:
    """The shard (0-based) that owns ``doc_id`` among ``count`` shards."""
    return jump_hash(doc_key(doc_id), count)


def parse_shard(value: str) -> tuple[int, int]:
    """``"i/N"`` as ``(i, N)``: shard ``i`` (0-based) of ``N``."""
    index, sep, count = value.strip().partition("/")
    try:
        if not sep:
            raise ValueError
        i, n = int(index), int(count)
    except ValueError:
        raise ValueError(f"shard must look like i/N, e.g. 0/4; got {value!r}") from None
    if n < 1 or not 0 <= i < n:
        raise ValueError(f"shard {value!r}: need N >= 1 and 0 <= i < N")
    return i, n


def shard_collection_name(name: str, index: int, count: int) -> str:
    return f"{name}-shard-{index}-of-{count}"


def shard_collection(source: Collection, index: int, count: int) -> Collection:
    """Shard ``index`` of ``count`` of ``source``, next to it on disk."""
    name = shard_collection_name(source.name, index, count)
    return Collection(name=name, root=source.root.parent / name)


def split_corpus(
    source: Collection, index: int, count: int, *, force: bool = False
) -> dict:
    """Write the documents of ``source`` that shard ``index`` of ``count``
    owns into that shard's ``corpus.parquet``, ready for ``ingest``.

    Skipped when the shard was already split the same way. An empty ``source``
    field is filled with the source collection's name, as ``ingest`` would,
    so source filters behave the same on every shard."""
    target = shard_collection(source, index, count)
    wanted = {"source": source.name, "index": index, "count": count}
    existing = read_json(target.shard_json)
    if (
        existing
        and not force
        and {k: existing.get(k) for k in wanted} == wanted
        and existing.get("routing") == ROUTING
        and target.corpus.exists()
    ):
        return existing
    if not source.corpus.exists():
        raise FileNotFoundError(
            f"{source.corpus} missing; run `semsearch download {source.name}`"
        )
    target.root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    corpus = pq.ParquetFile(source.corpus)
    schema = corpus.schema_arrow
    tmp = target.corpus.with_name(target.corpus.name + ".tmp")
    kept = total = 0
    with pq.ParquetWriter(tmp, schema) as writer:
        for batch in corpus.iter_batches(batch_size=8192):
            ids = batch.column("doc_id").to_pylist()
            mask = pa.array([shard_for(str(d), count) == index for d in ids])
            total += len(ids)
            rows = pa.Table.from_batches([batch]).filter(mask)
            if "source" in rows.column_names:
                column = rows.column("source")
                filled = pc.fill_null(column, "")
                filled = pc.if_else(
                    pc.equal(filled, ""),
                    pa.scalar(source.name, type=column.type),
                    filled,
                )
                rows = rows.set_column(
                    rows.column_names.index("source"), "source", filled
                )
            kept += rows.num_rows
            writer.write_table(rows.cast(schema))
    os.replace(tmp, target.corpus)
    manifest = {
        **wanted,
        "routing": ROUTING,
        "n_docs": kept,
        "source_docs": total,
        "seconds": round(time.perf_counter() - started, 3),
    }
    write_json(target.shard_json, manifest)
    return manifest


def check_position(collection: Collection, index: int, count: int) -> None:
    """Refuse a shard collection that a shard map lists in the wrong place:
    documents would be routed to a shard that doesn't own them. Collections
    not split by ``split_corpus`` have no ``shard.json`` and are accepted."""
    manifest = read_json(collection.shard_json)
    if not manifest:
        return
    built = (manifest.get("index"), manifest.get("count"))
    if built != (index, count):
        raise ValueError(
            f"{collection.name} was built as shard {built[0]}/{built[1]}, but the "
            f"shard map lists it as shard {index}/{count}; list the shards in "
            "order, one per shard"
        )
    if manifest.get("routing") != ROUTING:
        raise ValueError(
            f"{collection.name} was split with routing {manifest.get('routing')!r}"
            f", not {ROUTING!r}"
        )
