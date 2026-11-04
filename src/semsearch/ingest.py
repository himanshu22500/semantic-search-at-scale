"""Ingestion: normalise and chunk a corpus, then embed it in resumable shards.

Two steps, so the expensive one runs once:

1. ``prepare``: stream ``corpus.parquet``, normalise and chunk every document,
   and write fixed-size chunk shards. Seconds even at 1M documents.
2. ``embed``: embed each chunk shard that has no embedding shard yet, and
   save it as float16 ``.npy``. Each shard is written to a temporary file and
   renamed, and the manifest is updated atomically after it, so killing the job
   at any moment loses at most the shard in progress. Running it again resumes.

Throughput (chunks/s and documents/s) is recorded per shard in
``embeddings.json``, which is where the README's ingestion numbers come from.
"""

from __future__ import annotations

import os
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from semsearch.collection import Collection, read_json, write_json
from semsearch.embed import Embedder
from semsearch.text import chunk_document, embedding_input

CHUNK_SCHEMA = pa.schema(
    [
        ("chunk_id", pa.int64()),
        ("doc_id", pa.string()),
        ("chunk_no", pa.int32()),
        ("title", pa.string()),
        ("text", pa.string()),
        ("source", pa.string()),
        ("n_words", pa.int32()),
    ]
)


def prepare(
    collection: Collection,
    *,
    chunk_words: int,
    chunk_overlap: int,
    shard_size: int,
    force: bool = False,
) -> dict:
    """Chunk the corpus into shards. Skipped when the same settings already ran."""
    params = {
        "chunk_words": chunk_words,
        "chunk_overlap": chunk_overlap,
        "shard_size": shard_size,
    }
    existing = read_json(collection.chunks_json)
    if (
        existing
        and not force
        and existing.get("params") == params
        and all(collection.chunk_shard(s["name"]).exists() for s in existing["shards"])
    ):
        return existing
    if existing and read_json(collection.embeddings_json) and not force:
        raise RuntimeError(
            f"{collection.name}: chunking settings changed after embedding; "
            "pass --force to re-chunk and re-embed"
        )
    if not collection.corpus.exists():
        raise FileNotFoundError(
            f"{collection.corpus} missing; run `semsearch download {collection.name}`"
        )
    collection.chunks_dir.mkdir(parents=True, exist_ok=True)
    for old in collection.chunks_dir.glob("*.parquet"):
        old.unlink()
    started = time.perf_counter()
    shards: list[dict] = []
    buffer: dict[str, list] = {field.name: [] for field in CHUNK_SCHEMA}
    next_id = 0
    n_docs = 0

    def flush() -> None:
        if not buffer["chunk_id"]:
            return
        name = f"shard-{len(shards):05d}"
        table = pa.table(buffer, schema=CHUNK_SCHEMA)
        pq.write_table(table, collection.chunk_shard(name))
        shards.append({"name": name, "n": table.num_rows})
        for column in buffer.values():
            column.clear()

    corpus = pq.ParquetFile(collection.corpus)
    for batch in corpus.iter_batches(
        batch_size=8192, columns=["doc_id", "title", "text", "source"]
    ):
        rows = batch.to_pydict()
        for doc_id, title, text, source in zip(
            rows["doc_id"], rows["title"], rows["text"], rows["source"], strict=True
        ):
            n_docs += 1
            for chunk in chunk_document(
                doc_id, title, text, size=chunk_words, overlap=chunk_overlap
            ):
                buffer["chunk_id"].append(next_id)
                buffer["doc_id"].append(chunk.doc_id)
                buffer["chunk_no"].append(chunk.chunk_no)
                buffer["title"].append(chunk.title)
                buffer["text"].append(chunk.text)
                buffer["source"].append(source or collection.name)
                buffer["n_words"].append(chunk.n_words)
                next_id += 1
                if len(buffer["chunk_id"]) >= shard_size:
                    flush()
    flush()
    manifest = {
        "params": params,
        "n_docs": n_docs,
        "n_chunks": next_id,
        "shards": shards,
        "seconds": round(time.perf_counter() - started, 3),
    }
    write_json(collection.chunks_json, manifest)
    return manifest


@dataclass
class ShardStat:
    name: str
    n: int
    seconds: float

    @property
    def rate(self) -> float:
        return self.n / self.seconds if self.seconds else 0.0


def hardware() -> dict:
    """What a benchmark ran on, stored next to every number it produced."""
    info = {
        "machine": platform.machine(),
        "system": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import subprocess

        if platform.system() == "Darwin":
            info["chip"] = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            mem = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            if mem.isdigit():
                info["ram_gb"] = round(int(mem) / 2**30)
            info["os"] = (
                "macOS "
                + subprocess.run(
                    ["sw_vers", "-productVersion"],
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout.strip()
            )
    except OSError:
        pass
    return info


def embed(
    collection: Collection,
    embedder: Embedder,
    *,
    backend: str = "",
    device: str = "",
    batch_size: int = 128,
    max_rate: float = 0.0,
    limit_shards: int | None = None,
    force: bool = False,
    reuse_from: list[Collection] = (),  # type: ignore[assignment]
    progress: Callable[[ShardStat, int, int, float], None] | None = None,
) -> dict:
    """Embed every chunk shard that isn't embedded yet; resumable.

    ``max_rate`` (chunks/s, 0 = unlimited) throttles the job on a shared
    machine. ``limit_shards`` stops after that many new shards (for tests and
    for chopping a long run into pieces). ``reuse_from``: collections whose
    embedding shards are hard-linked instead of recomputed when their chunk
    shard is identical and they used the same model (``msmarco-1m`` is a
    prefix of ``msmarco-full``, so its shards are reused, not re-embedded).
    """
    names = collection.shard_names()
    chunks_manifest = read_json(collection.chunks_json) or {}
    sizes = {s["name"]: s["n"] for s in chunks_manifest.get("shards", [])}
    manifest = read_json(collection.embeddings_json)
    if manifest and (manifest.get("model") != embedder.name) and not force:
        raise RuntimeError(
            f"{collection.name} is embedded with {manifest.get('model')}, "
            f"not {embedder.name}; pass --force to re-embed"
        )
    if not manifest or force:
        manifest = {
            "model": embedder.name,
            "dim": embedder.dim,
            "dtype": "float16",
            "shards": {},
        }
        for old in collection.emb_dir.glob("*.npy"):
            old.unlink()
    manifest["backend"] = backend
    manifest["device"] = device
    manifest["batch_size"] = batch_size
    manifest["hardware"] = hardware()
    collection.emb_dir.mkdir(parents=True, exist_ok=True)

    todo = [
        n
        for n in names
        if n not in manifest["shards"] or not collection.emb_shard(n).exists()
    ]
    if limit_shards is not None:
        todo = todo[:limit_shards]
    done_before = sum(manifest["shards"][n]["n"] for n in manifest["shards"])
    total = sum(sizes.values()) or done_before
    for name in todo:
        donor = _reusable(collection, name, embedder.name, reuse_from)
        if donor is not None:
            target = collection.emb_shard(name)
            target.unlink(missing_ok=True)
            os.link(donor.emb_shard(name), target)
            entry = dict(read_json(donor.embeddings_json)["shards"][name])
            manifest["shards"][name] = {**entry, "reused_from": donor.name}
            manifest.update(_totals(manifest, chunks_manifest))
            write_json(collection.embeddings_json, manifest)
            done_before += entry["n"]
            continue
        wall_started = time.perf_counter()
        table = pq.read_table(collection.chunk_shard(name), columns=["title", "text"])
        texts = [
            embedding_input(title, text)
            for title, text in zip(
                table.column("title").to_pylist(),
                table.column("text").to_pylist(),
                strict=True,
            )
        ]
        started = time.perf_counter()
        vectors = embedder.embed_documents(texts)
        elapsed = time.perf_counter() - started
        if max_rate > 0:  # sleep off the time the cap says this shard should take
            floor = len(texts) / max_rate
            if elapsed < floor:
                time.sleep(floor - elapsed)
        if vectors.shape != (len(texts), embedder.dim):
            raise RuntimeError(f"{name}: embedder returned shape {vectors.shape}")
        target = collection.emb_shard(name)
        tmp = target.with_name(target.name + ".tmp.npy")
        np.save(tmp, vectors.astype(np.float16))
        os.replace(tmp, target)
        stat = ShardStat(name=name, n=len(texts), seconds=elapsed)
        manifest["shards"][name] = {
            "n": stat.n,
            "seconds": round(stat.seconds, 4),  # model time
            "wall": round(time.perf_counter() - wall_started, 4),  # + read, save
        }
        manifest.update(_totals(manifest, chunks_manifest))
        write_json(collection.embeddings_json, manifest)
        done_before += stat.n
        if progress:
            progress(stat, done_before, total, manifest["chunks_per_sec"])
    manifest.update(_totals(manifest, chunks_manifest))
    manifest["complete"] = all(n in manifest["shards"] for n in names)
    write_json(collection.embeddings_json, manifest)
    return manifest


def _reusable(
    collection: Collection, shard: str, model: str, donors: list[Collection]
) -> Collection | None:
    """A donor collection that already embedded an identical chunk shard."""
    if not donors:
        return None
    mine = pq.read_table(
        collection.chunk_shard(shard), columns=["doc_id", "title", "text"]
    )
    for donor in donors:
        manifest = read_json(donor.embeddings_json) or {}
        if manifest.get("model") != model or shard not in manifest.get("shards", {}):
            continue
        if not (donor.emb_shard(shard).exists() and donor.chunk_shard(shard).exists()):
            continue
        theirs = pq.read_table(
            donor.chunk_shard(shard), columns=["doc_id", "title", "text"]
        )
        if theirs.equals(mine):
            return donor
    return None


def _totals(manifest: dict, chunks_manifest: dict) -> dict:
    shards = manifest["shards"].values()
    n_all = sum(s["n"] for s in shards)
    # Throughput counts what was embedded here; reused shards were measured in
    # the collection that embedded them.
    own = [s for s in shards if "reused_from" not in s]
    n = sum(s["n"] for s in own)
    seconds = sum(s["seconds"] for s in own)
    wall = sum(s.get("wall", s["seconds"]) for s in own)
    n_chunks = chunks_manifest.get("n_chunks") or n
    n_docs = chunks_manifest.get("n_docs") or n
    # documents/s counts source documents, pro rata for a partial run
    docs = n_docs * (n / n_chunks) if n_chunks else 0
    return {
        "n_embedded": n_all,
        "n_reused": n_all - n,
        "embed_seconds": round(seconds, 3),
        "chunks_per_sec": round(n / seconds, 1) if seconds else 0.0,
        "docs_per_sec": round(docs / seconds, 1) if seconds else 0.0,
        "wall_seconds": round(wall, 3),
        "wall_chunks_per_sec": round(n / wall, 1) if wall else 0.0,
    }
