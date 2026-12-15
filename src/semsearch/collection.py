"""On-disk layout of one collection, and its JSON manifests.

```
data/collections/<name>/
  corpus.parquet  queries.parquet  qrels.tsv  dataset.json   (datasets.py)
  chunks/shard-00000.parquet ...   chunks.json               (ingest: prepare)
  emb/shard-00000.npy ...          embeddings.json           (ingest: embed)
  lance/                           vector.json               (index: vector)
  bm25/                            bm25.json                 (index: bm25)
  shard.json                       (a shard of another collection: sharding.py)
```

Chunk shard ``i`` and embedding shard ``i`` hold the same rows in the same
order; ``chunk_id`` is the global row number across shards.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from semsearch.datasets import collection_dir

# Version of the on-disk index layout (LanceDB table columns, tantivy schema).
# Bump it whenever either changes; an index built with another version refuses
# to open and says to run `semsearch reindex`, which migrates it.
#   1: chunk rows with content_hash; doc_id scalar index; incremental updates.
SCHEMA_VERSION = 1


class SchemaVersionError(RuntimeError):
    """An index was built with a different schema version."""


def check_schema(manifest: dict | None, what: str, name: str) -> None:
    found = (manifest or {}).get("schema_version")
    if found != SCHEMA_VERSION:
        raise SchemaVersionError(
            f"{name}: {what} index has schema version {found}, this build needs "
            f"{SCHEMA_VERSION}; run `semsearch reindex {name}`"
        )


def write_json(path: Path, data: dict) -> None:
    """Write atomically: a crash mid-write never leaves half a manifest."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


@dataclass(frozen=True)
class Collection:
    name: str
    root: Path

    @classmethod
    def open(cls, data_dir: Path, name: str) -> Collection:
        return cls(name=name, root=collection_dir(data_dir, name))

    # files from the download step
    @property
    def corpus(self) -> Path:
        return self.root / "corpus.parquet"

    @property
    def queries(self) -> Path:
        return self.root / "queries.parquet"

    @property
    def qrels(self) -> Path:
        return self.root / "qrels.tsv"

    @property
    def dataset_json(self) -> Path:
        return self.root / "dataset.json"

    # ingest
    @property
    def chunks_dir(self) -> Path:
        return self.root / "chunks"

    @property
    def chunks_json(self) -> Path:
        return self.root / "chunks.json"

    @property
    def emb_dir(self) -> Path:
        return self.root / "emb"

    @property
    def embeddings_json(self) -> Path:
        return self.root / "embeddings.json"

    # indexes
    @property
    def lance_dir(self) -> Path:
        return self.root / "lance"

    @property
    def vector_json(self) -> Path:
        return self.root / "vector.json"

    @property
    def bm25_dir(self) -> Path:
        return self.root / "bm25"

    @property
    def bm25_json(self) -> Path:
        return self.root / "bm25.json"

    # sharding: which collection this one is a shard of, and which shard
    @property
    def shard_json(self) -> Path:
        return self.root / "shard.json"

    def shard_names(self) -> list[str]:
        manifest = read_json(self.chunks_json)
        if not manifest:
            raise FileNotFoundError(
                f"{self.name}: no chunks yet; run `semsearch ingest {self.name}`"
            )
        return [shard["name"] for shard in manifest["shards"]]

    def chunk_shard(self, name: str) -> Path:
        return self.chunks_dir / f"{name}.parquet"

    def emb_shard(self, name: str) -> Path:
        return self.emb_dir / f"{name}.npy"

    def iter_chunks(self, columns: list[str] | None = None) -> Iterator[pa.Table]:
        for name in self.shard_names():
            yield pq.read_table(self.chunk_shard(name), columns=columns)

    def iter_embeddings(self) -> Iterator[np.ndarray]:
        """Embedding shards in chunk order, memory-mapped (float16)."""
        for name in self.shard_names():
            yield np.load(self.emb_shard(name), mmap_mode="r")

    def info(self) -> dict:
        info = {
            "name": self.name,
            "dataset": read_json(self.dataset_json),
            "chunks": read_json(self.chunks_json),
            "embeddings": _summary(read_json(self.embeddings_json)),
            "vector": read_json(self.vector_json),
            "bm25": read_json(self.bm25_json),
        }
        shard = read_json(self.shard_json)
        if shard:
            info["shard"] = shard
        return info


def _summary(manifest: dict | None) -> dict | None:
    if not manifest:
        return None
    return {k: v for k, v in manifest.items() if k != "shards"} | {
        "shards_done": len(manifest.get("shards", {}))
    }
