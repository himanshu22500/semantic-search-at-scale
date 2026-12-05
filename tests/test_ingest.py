"""Chunking into shards, and resumable, throttled, reusable embedding.

The tiny corpus at chunk_words=16, overlap=4 is 15 chunks (d1-d11 one each, d12
four); shard_size=4 makes shards of 4, 4, 4 and 3.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import pyarrow.parquet as pq
import pytest
from corpus import DOCS, write_corpus

from semsearch import ingest
from semsearch.collection import Collection, read_json
from semsearch.embed import HashEmbedder
from semsearch.ingest import embed, prepare
from semsearch.text import embedding_input

PARAMS = {"chunk_words": 16, "chunk_overlap": 4, "shard_size": 4}
SHARDS = ["shard-00000", "shard-00001", "shard-00002", "shard-00003"]
N_CHUNKS = 15


class CountingEmbedder(HashEmbedder):
    """A HashEmbedder that counts the texts it embeds."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__(dim)
        self.texts: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.texts.extend(texts)
        return super().embed_documents(texts)


@pytest.fixture
def prepared(tiny) -> Collection:
    prepare(tiny, **PARAMS)
    return tiny


def all_chunks(collection: Collection) -> dict[str, list]:
    columns: dict[str, list] = {}
    for table in collection.iter_chunks():
        for name, values in table.to_pydict().items():
            columns.setdefault(name, []).extend(values)
    return columns


# --- prepare -------------------------------------------------------------------- #


def test_prepare_writes_shards_of_shard_size(tiny):
    manifest = prepare(tiny, **PARAMS)
    assert manifest["params"] == PARAMS
    assert manifest["n_docs"] == len(DOCS)
    assert manifest["n_chunks"] == N_CHUNKS
    assert manifest["shards"] == [
        {"name": "shard-00000", "n": 4},
        {"name": "shard-00001", "n": 4},
        {"name": "shard-00002", "n": 4},
        {"name": "shard-00003", "n": 3},
    ]
    assert read_json(tiny.chunks_json) == manifest
    assert tiny.shard_names() == SHARDS
    assert sorted(p.name for p in tiny.chunks_dir.iterdir()) == [
        f"{name}.parquet" for name in SHARDS
    ]
    for shard in manifest["shards"]:
        assert pq.read_metadata(tiny.chunk_shard(shard["name"])).num_rows == shard["n"]


def test_prepare_chunk_ids_are_global_and_contiguous(prepared):
    chunks = all_chunks(prepared)
    assert chunks["chunk_id"] == list(range(N_CHUNKS))
    assert pq.read_table(prepared.chunk_shard("shard-00001")).column(
        "chunk_id"
    ).to_pylist() == [4, 5, 6, 7]


def test_prepare_keeps_document_order_chunk_numbers_and_metadata(prepared):
    chunks = all_chunks(prepared)
    assert chunks["doc_id"] == [d[0] for d in DOCS[:11]] + ["d12"] * 4
    assert chunks["chunk_no"] == [0] * 11 + [0, 1, 2, 3]
    assert chunks["source"] == [d[3] for d in DOCS[:11]] + ["misc"] * 4
    assert chunks["title"][:11] == [d[1] for d in DOCS[:11]]
    assert chunks["n_words"][11:] == [16, 16, 16, 16]
    assert chunks["text"][14].endswith("the finale mentions espresso coffee.")
    assert all(
        n == len(t.split())
        for n, t in zip(chunks["n_words"], chunks["text"], strict=True)
    )


def test_prepare_is_idempotent(prepared, monkeypatch):
    first = read_json(prepared.chunks_json)

    def no_rechunking(*args, **kwargs):
        raise AssertionError("the corpus was read again")

    monkeypatch.setattr(ingest.pq, "ParquetFile", no_rechunking)
    assert prepare(prepared, **PARAMS) == first


def test_prepare_redoes_missing_shards(prepared):
    prepared.chunk_shard("shard-00002").unlink()
    manifest = prepare(prepared, **PARAMS)
    assert manifest["n_chunks"] == N_CHUNKS
    assert prepared.chunk_shard("shard-00002").exists()


def test_prepare_rechunks_when_params_change_before_embedding(prepared):
    manifest = prepare(prepared, chunk_words=16, chunk_overlap=4, shard_size=8)
    assert [s["n"] for s in manifest["shards"]] == [8, 7]
    # stale shards from the old layout are removed
    assert sorted(p.stem for p in prepared.chunks_dir.glob("*.parquet")) == [
        "shard-00000",
        "shard-00001",
    ]


def test_prepare_refuses_param_changes_after_embedding(prepared, embedder):
    embed(prepared, embedder)
    with pytest.raises(RuntimeError, match="--force"):
        prepare(prepared, chunk_words=8, chunk_overlap=2, shard_size=4)
    assert read_json(prepared.chunks_json)["params"] == PARAMS  # untouched

    manifest = prepare(
        prepared, chunk_words=8, chunk_overlap=2, shard_size=4, force=True
    )
    assert manifest["params"]["chunk_words"] == 8
    assert manifest["n_chunks"] > N_CHUNKS


def test_prepare_without_a_corpus_raises(data_dir):
    with pytest.raises(FileNotFoundError, match="semsearch download"):
        prepare(Collection.open(data_dir, "missing"), **PARAMS)


def test_shard_names_before_prepare_raises(tiny):
    with pytest.raises(FileNotFoundError, match="semsearch ingest"):
        tiny.shard_names()


# --- embed ---------------------------------------------------------------------- #


def test_embed_writes_float16_shards_aligned_with_chunks(prepared, embedder):
    manifest = embed(prepared, embedder)
    assert manifest["complete"] is True
    assert (manifest["model"], manifest["dim"], manifest["dtype"]) == (
        "hash-64",
        64,
        "float16",
    )
    shards = list(prepared.iter_embeddings())
    assert [s.shape for s in shards] == [(4, 64), (4, 64), (4, 64), (3, 64)]
    assert all(s.dtype == np.float16 for s in shards)

    # row i of an embedding shard is chunk i of the chunk shard
    table = pq.read_table(prepared.chunk_shard("shard-00003"))
    texts = [
        embedding_input(t, x)
        for t, x in zip(
            table.column("title").to_pylist(),
            table.column("text").to_pylist(),
            strict=True,
        )
    ]
    expected = embedder.embed_documents(texts)
    np.testing.assert_allclose(shards[3].astype(np.float32), expected, atol=1e-3)
    norms = np.linalg.norm(np.concatenate(shards).astype(np.float32), axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-2)
    assert not list(prepared.emb_dir.glob("*.tmp.npy"))


def test_embed_records_throughput(prepared, embedder):
    manifest = embed(prepared, embedder, backend="hash", device="cpu", batch_size=7)
    for key in (
        "n_embedded",
        "n_reused",
        "embed_seconds",
        "chunks_per_sec",
        "docs_per_sec",
        "wall_seconds",
        "wall_chunks_per_sec",
    ):
        assert key in manifest, key
    assert manifest["n_embedded"] == N_CHUNKS
    assert manifest["n_reused"] == 0
    assert (manifest["backend"], manifest["device"], manifest["batch_size"]) == (
        "hash",
        "cpu",
        7,
    )
    assert {"machine", "python", "cpu_count"} <= set(manifest["hardware"])
    assert set(manifest["shards"]) == set(SHARDS)
    for name, shard in manifest["shards"].items():
        assert set(shard) == {"n", "seconds", "wall"}, name
        assert shard["wall"] >= shard["seconds"] >= 0
    assert sum(s["n"] for s in manifest["shards"].values()) == N_CHUNKS
    info = prepared.info()["embeddings"]
    assert info["shards_done"] == 4 and "shards" not in info


def test_embed_is_resumable(prepared):
    counting = CountingEmbedder()
    first = embed(prepared, counting, limit_shards=1)
    assert first["complete"] is False
    assert list(first["shards"]) == ["shard-00000"]
    assert first["n_embedded"] == 4
    assert len(counting.texts) == 4
    assert read_json(prepared.embeddings_json)["complete"] is False

    second = embed(prepared, counting)
    assert second["complete"] is True
    assert second["n_embedded"] == N_CHUNKS
    assert len(counting.texts) == N_CHUNKS  # the first shard was not redone

    third = embed(prepared, counting)
    assert third["complete"] is True
    assert len(counting.texts) == N_CHUNKS  # nothing left to do


def test_embed_redoes_a_shard_whose_file_is_missing(prepared):
    counting = CountingEmbedder()
    embed(prepared, counting)
    prepared.emb_shard("shard-00001").unlink()
    counting.texts.clear()
    manifest = embed(prepared, counting)
    assert len(counting.texts) == 4
    assert manifest["complete"] is True
    assert prepared.emb_shard("shard-00001").exists()


def test_embed_reports_progress(prepared, embedder):
    calls = []
    embed(prepared, embedder, progress=lambda *args: calls.append(args))
    assert [stat.name for stat, *_ in calls] == SHARDS
    assert [done for _, done, _, _ in calls] == [4, 8, 12, 15]
    assert {total for _, _, total, _ in calls} == {N_CHUNKS}
    stat = calls[0][0]
    assert stat.n == 4
    assert stat.rate == (stat.n / stat.seconds if stat.seconds else 0.0)


def test_max_rate_throttles(prepared, embedder, monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(ingest.time, "sleep", sleeps.append)
    embed(prepared, embedder, max_rate=2.0)  # 2 chunks/s: 4 chunks take >= 2 s
    assert len(sleeps) == 4
    for seconds, n in zip(sleeps, [4, 4, 4, 3], strict=True):
        assert 0 < seconds <= n / 2.0
        assert seconds == pytest.approx(n / 2.0, abs=0.5)


def test_no_throttle_by_default(prepared, embedder, monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(ingest.time, "sleep", sleeps.append)
    embed(prepared, embedder)
    assert sleeps == []


def test_model_mismatch_raises_without_force(prepared, embedder):
    embed(prepared, embedder)
    with pytest.raises(RuntimeError, match="hash-64"):
        embed(prepared, HashEmbedder(32))
    assert read_json(prepared.embeddings_json)["model"] == "hash-64"

    manifest = embed(prepared, HashEmbedder(32), force=True)
    assert (manifest["model"], manifest["dim"], manifest["complete"]) == (
        "hash-32",
        32,
        True,
    )
    assert all(s.shape[1] == 32 for s in prepared.iter_embeddings())


def test_force_re_embeds_everything(prepared):
    counting = CountingEmbedder()
    embed(prepared, counting)
    embed(prepared, counting, force=True)
    assert len(counting.texts) == 2 * N_CHUNKS


def test_embedder_returning_the_wrong_shape_raises(prepared):
    class Broken(HashEmbedder):
        def embed_documents(self, texts):
            return np.zeros((len(texts), self.dim + 1), dtype=np.float32)

    with pytest.raises(RuntimeError, match="shape"):
        embed(prepared, Broken(64))


# --- reuse_from ----------------------------------------------------------------- #


def two_collections(data_dir) -> tuple[Collection, Collection]:
    write_corpus(data_dir, "donor")
    write_corpus(data_dir, "copy")
    donor = Collection.open(data_dir, "donor")
    copy = Collection.open(data_dir, "copy")
    prepare(donor, **PARAMS)
    prepare(copy, **PARAMS)
    return donor, copy


def test_reuse_from_hard_links_identical_shards(data_dir):
    donor, copy = two_collections(data_dir)
    embed(donor, HashEmbedder(64))
    counting = CountingEmbedder(64)
    manifest = embed(copy, counting, reuse_from=[donor])

    assert counting.texts == []  # embedded nothing itself
    assert manifest["complete"] is True
    assert manifest["n_embedded"] == N_CHUNKS
    assert manifest["n_reused"] == N_CHUNKS
    assert manifest["chunks_per_sec"] == 0.0  # no throughput of its own
    for name in SHARDS:
        assert manifest["shards"][name]["reused_from"] == "donor"
        assert os.path.samefile(copy.emb_shard(name), donor.emb_shard(name))
    on_disk = read_json(copy.embeddings_json)
    assert on_disk["shards"]["shard-00000"]["reused_from"] == "donor"


def test_reuse_from_embeds_shards_that_differ(data_dir):
    donor, copy = two_collections(data_dir)
    embed(donor, HashEmbedder(64))
    # change d1 (the first chunk of the first shard) in the second collection
    table = pq.read_table(copy.corpus)
    texts = table.column("text").to_pylist()
    texts[0] = "uv resolves dependencies very quickly."
    pq.write_table(table.set_column(2, "text", [texts]), copy.corpus)
    prepare(copy, **PARAMS, force=True)

    counting = CountingEmbedder(64)
    manifest = embed(copy, counting, reuse_from=[donor])
    assert len(counting.texts) == 4  # only shard-00000
    assert "reused_from" not in manifest["shards"]["shard-00000"]
    assert all(manifest["shards"][n]["reused_from"] == "donor" for n in SHARDS[1:])
    assert not os.path.samefile(
        copy.emb_shard("shard-00000"), donor.emb_shard("shard-00000")
    )
    assert manifest["n_reused"] == N_CHUNKS - 4


def test_reuse_from_ignores_a_donor_with_another_model(data_dir):
    donor, copy = two_collections(data_dir)
    embed(donor, HashEmbedder(32))
    counting = CountingEmbedder(64)
    manifest = embed(copy, counting, reuse_from=[donor])
    assert len(counting.texts) == N_CHUNKS
    assert manifest["n_reused"] == 0
