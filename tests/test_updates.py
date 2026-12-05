"""Incremental upserts and deletes on a live collection, and reindex."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from semsearch import vector_index
from semsearch.bm25 import BM25Index
from semsearch.collection import SchemaVersionError, read_json, write_json
from semsearch.config import Settings
from semsearch.embed import HashEmbedder
from semsearch.search import SearchParams
from semsearch.updates import delete_documents, reindex, upsert_documents
from semsearch.vector_index import VectorIndex, open_table

N_CHUNKS = 15  # the indexed tiny corpus
SETTINGS = Settings(_env_file=None, chunk_words=256, chunk_overlap=32)
KOMBUCHA = {
    "doc_id": "d13",
    "title": "Kombucha",
    "text": "Kombucha is sweet tea fermented by a scoby culture.",
    "source": "food",
}


class CountingEmbedder(HashEmbedder):
    def __init__(self, dim: int = 64) -> None:
        super().__init__(dim)
        self.texts: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.texts.extend(texts)
        return super().embed_documents(texts)


def upsert(collection, docs, embedder=None, settings=SETTINGS):
    return upsert_documents(
        collection, docs, embedder or HashEmbedder(64), settings=settings
    )


def doc_ids(engine, query, mode, k=20):
    return [h.doc_id for h in engine.search(query, SearchParams(k=k, mode=mode)).hits]


def table_rows(collection) -> dict[str, list]:
    table = open_table(collection)
    return table.to_arrow().to_pydict()


def stored_vectors(collection, doc_id) -> dict[int, np.ndarray]:
    rows = table_rows(collection)
    return {
        no: np.asarray(vec)
        for d, no, vec in zip(
            rows["doc_id"], rows["chunk_no"], rows["vector"], strict=True
        )
        if d == doc_id
    }


# --- upsert --------------------------------------------------------------------- #


def test_upserted_document_is_searchable_after_refresh(engine, indexed):
    result = upsert(indexed, [KOMBUCHA])
    assert result["upserted"] == 1 and result["unchanged"] == 0
    assert result["chunks_added"] == 1 and result["chunks_embedded"] == 1
    assert result["chunks_deleted"] == 0

    engine.refresh()
    for mode in ("bm25", "vector", "hybrid"):
        assert doc_ids(engine, "kombucha scoby tea", mode)[0] == "d13", mode
    assert engine.vector.count() == N_CHUNKS + 1
    assert engine.bm25.count() == N_CHUNKS + 1
    hit = engine.search("kombucha", SearchParams(mode="bm25")).hits[0]
    assert (hit.title, hit.source, hit.chunk_no) == ("Kombucha", "food", 0)

    manifest = read_json(indexed.vector_json)
    assert manifest["rows"] == N_CHUNKS + 1
    assert manifest["next_chunk_id"] == N_CHUNKS + 1
    assert read_json(indexed.bm25_json)["docs"] == N_CHUNKS + 1


def test_source_defaults_to_the_collection_name(engine, indexed):
    upsert(indexed, [{"doc_id": "d13", "text": "kombucha scoby"}])
    engine.refresh()
    hit = engine.search("kombucha", SearchParams(mode="bm25")).hits[0]
    assert hit.source == "tiny"
    assert hit.title == ""


def test_identical_upsert_is_a_no_op(indexed):
    upsert(indexed, [KOMBUCHA])
    version = open_table(indexed).version
    counting = CountingEmbedder()
    result = upsert(indexed, [KOMBUCHA], counting)
    assert result["upserted"] == 0
    assert result["unchanged"] == 1
    assert result["chunks_added"] == result["chunks_embedded"] == 0
    assert counting.texts == []
    assert open_table(indexed).version == version  # nothing written


def test_re_upserting_an_indexed_document_unchanged_is_a_no_op(indexed):
    # d6 exactly as the corpus has it, chunked as the index was built (16/4)
    counting = CountingEmbedder()
    d6 = {
        "doc_id": "d6",
        "title": "Espresso",
        "text": "Espresso forces hot water through finely ground coffee at high "
        "pressure.",
        "source": "food",
    }
    settings = Settings(_env_file=None, chunk_words=16, chunk_overlap=4)
    result = upsert(indexed, [d6], counting, settings=settings)
    assert result["unchanged"] == 1 and counting.texts == []


def test_editing_a_document_replaces_its_chunks(engine, indexed):
    edited = {
        "doc_id": "d6",
        "title": "Cold brew",
        "text": "Cold brew steeps coarse grounds in cold water overnight.",
        "source": "food",
    }
    result = upsert(indexed, [edited])
    assert result["upserted"] == 1
    assert result["chunks_deleted"] == 1 and result["chunks_added"] == 1

    engine.refresh()
    for mode in ("bm25", "vector"):
        assert doc_ids(engine, "cold brew overnight", mode)[0] == "d6", mode
    # the old text is gone from the keyword index ("pressure" was only in d6)
    assert "d6" not in doc_ids(engine, "pressure", "bm25")
    assert doc_ids(engine, "pressure", "bm25") == []
    rows = table_rows(indexed)
    assert rows["doc_id"].count("d6") == 1
    assert engine.vector.count() == engine.bm25.count() == N_CHUNKS


def test_unchanged_chunks_keep_their_vectors(indexed):
    settings = Settings(_env_file=None, chunk_words=8, chunk_overlap=0)
    words = [f"term{i}" for i in range(24)]  # three 8-word chunks
    long_doc = {"doc_id": "long", "title": "Long", "text": " ".join(words)}
    first = upsert(indexed, [long_doc], settings=settings)
    assert first["chunks_added"] == first["chunks_embedded"] == 3
    before = stored_vectors(indexed, "long")

    words[-1] = "changed"  # only the last chunk changes
    counting = CountingEmbedder()
    second = upsert(
        indexed, [{**long_doc, "text": " ".join(words)}], counting, settings=settings
    )
    assert second["chunks_added"] == 3
    assert second["chunks_deleted"] == 3
    assert second["chunks_embedded"] == 1 < second["chunks_added"]
    assert counting.texts == [
        "Long. term16 term17 term18 term19 term20 term21 term22 changed"
    ]
    after = stored_vectors(indexed, "long")
    np.testing.assert_array_equal(after[0], before[0])
    np.testing.assert_array_equal(after[1], before[1])
    assert not np.allclose(after[2], before[2])


def test_last_copy_of_a_repeated_doc_id_wins(engine, indexed):
    result = upsert(
        indexed,
        [
            {"doc_id": "d13", "text": "first version mentions kombucha"},
            {"doc_id": "d13", "text": "second version mentions kefir"},
        ],
    )
    assert result["upserted"] == 1 and result["chunks_added"] == 1
    engine.refresh()
    assert doc_ids(engine, "kefir", "bm25") == ["d13"]
    assert doc_ids(engine, "kombucha", "bm25") == []


def test_chunk_ids_stay_unique_across_upserts_and_deletes(indexed):
    delete_documents(indexed, ["d1"])  # frees chunk id 0; row count drops
    upsert(indexed, [KOMBUCHA])
    upsert(indexed, [{**KOMBUCHA, "text": "Kombucha, edited."}])
    upsert(indexed, [{"doc_id": "d14", "text": "kefir grains"}])
    ids = table_rows(indexed)["chunk_id"]
    assert len(ids) == len(set(ids))
    assert sorted(ids)[-3:] == [14, 16, 17]  # 15 was replaced by 16
    assert read_json(indexed.vector_json)["next_chunk_id"] == 18
    # and the keyword index agrees on which chunk ids exist
    bm25 = BM25Index(indexed)
    assert [h.chunk_id for h in bm25.search("kombucha kefir")] in ([16, 17], [17, 16])


def test_upsert_with_another_embedder_raises(indexed):
    with pytest.raises(ValueError, match="hash-64"):
        upsert(indexed, [KOMBUCHA], HashEmbedder(32))


def test_upsert_without_an_embedder_raises(indexed):
    with pytest.raises(ValueError, match="embedder"):
        upsert_documents(indexed, [KOMBUCHA], None, settings=SETTINGS)


INVALID_DOCS = [
    {"doc_id": "x", "text": "", "title": ""},
    {"doc_id": "x", "text": "   \x00 "},
    {"doc_id": "x"},
    {"doc_id": "", "text": "has text"},
    {"doc_id": "   ", "text": "has text"},
    {"text": "no id"},
]


def test_invalid_documents_raise(indexed):
    for doc in INVALID_DOCS:
        with pytest.raises(ValueError):
            upsert(indexed, [doc])
    assert open_table(indexed).count_rows() == N_CHUNKS  # nothing half-written


def test_a_bad_document_rejects_the_whole_batch(indexed):
    with pytest.raises(ValueError):
        upsert(indexed, [KOMBUCHA, {"doc_id": "", "text": "x"}])
    assert "d13" not in table_rows(indexed)["doc_id"]


# --- delete --------------------------------------------------------------------- #


def test_delete_removes_from_both_indexes(engine, indexed):
    assert "d6" in doc_ids(engine, "espresso", "bm25")
    result = delete_documents(indexed, ["d6", "nope", "d6", " "])
    assert result["deleted_docs"] == 1
    assert result["missing_docs"] == 1  # "nope"; blanks and repeats don't count
    assert result["chunks_deleted"] == 1

    engine.refresh()
    for mode in ("bm25", "vector", "hybrid"):
        assert "d6" not in doc_ids(engine, "espresso coffee pressure", mode), mode
    assert doc_ids(engine, "espresso", "bm25") == ["d12"]
    assert engine.vector.count() == engine.bm25.count() == N_CHUNKS - 1
    assert read_json(indexed.vector_json)["rows"] == N_CHUNKS - 1
    assert read_json(indexed.bm25_json)["docs"] == N_CHUNKS - 1


def test_delete_a_multi_chunk_document(engine, indexed):
    result = delete_documents(indexed, ["d12"])
    assert (result["deleted_docs"], result["chunks_deleted"]) == (1, 4)
    engine.refresh()
    assert engine.vector.count() == engine.bm25.count() == N_CHUNKS - 4
    assert doc_ids(engine, "word1 finale", "bm25") == []


def test_delete_of_unknown_ids_changes_nothing(indexed):
    version = open_table(indexed).version
    result = delete_documents(indexed, ["nope", "also-nope"])
    assert (
        result["deleted_docs"],
        result["missing_docs"],
        result["chunks_deleted"],
    ) == (
        0,
        2,
        0,
    )
    assert open_table(indexed).version == version


def test_quotes_in_doc_ids_are_safe(engine, indexed):
    upsert(indexed, [{"doc_id": "o'brien", "text": "kombucha scoby"}])
    result = delete_documents(indexed, ["o'brien"])
    assert result["deleted_docs"] == 1
    engine.refresh()
    assert doc_ids(engine, "kombucha", "bm25") == []
    assert open_table(indexed).count_rows() == N_CHUNKS


# --- reindex -------------------------------------------------------------------- #


def test_reindex_rebuilds_bm25_from_the_table(engine, indexed):
    upsert(indexed, [KOMBUCHA])
    delete_documents(indexed, ["d1", "d12"])
    # a write that reached LanceDB but not tantivy (a crash between the two)
    open_table(indexed).delete("doc_id = 'd6'")
    engine.refresh()
    assert "d6" in doc_ids(engine, "espresso", "bm25")  # BM25 is stale

    report = reindex(indexed)
    rows = N_CHUNKS + 1 - 1 - 4 - 1
    assert report["rows"] == rows
    assert report["schema_version"] == 1
    assert read_json(indexed.bm25_json)["docs"] == rows
    assert read_json(indexed.vector_json)["rows"] == rows

    bm25 = BM25Index(indexed)
    assert bm25.count() == rows == open_table(indexed).count_rows()
    assert [h.doc_id for h in bm25.search("espresso")] == []
    assert [h.doc_id for h in bm25.search("kombucha")] == ["d13"]
    vector = VectorIndex(indexed)
    assert vector.count() == rows


def test_rows_added_after_ann_training_are_found_and_reindex_retrains(
    indexed, embedder
):
    vector_index.build(indexed, index_type="IVF_FLAT", num_partitions=2, force_ann=True)
    upsert(indexed, [KOMBUCHA])
    query = embedder.embed_queries(["kombucha scoby tea"])[0]
    # the new row is outside the trained index: scanned as the unindexed tail
    assert VectorIndex(indexed).search(query, 1, nprobes=2)[0].doc_id == "d13"

    reindex(indexed)
    manifest = read_json(indexed.vector_json)
    assert manifest["index_type"] == "IVF_FLAT"
    assert manifest["num_partitions"] == 4  # retrained over 16 rows: sqrt(16)
    retrained = VectorIndex(indexed)
    assert retrained.has_ann
    assert retrained.search(query, 1, nprobes=4)[0].doc_id == "d13"


def test_reindex_bm25_only(indexed):
    open_table(indexed).delete("doc_id = 'd6'")
    report = reindex(indexed, bm25_only=True)
    assert "optimize_seconds" not in report
    assert BM25Index(indexed).count() == N_CHUNKS - 1


def test_reindex_restores_next_chunk_id(indexed):
    manifest = read_json(indexed.vector_json)
    del manifest["next_chunk_id"]
    write_json(indexed.vector_json, manifest)
    open_table(indexed).delete("doc_id = 'd1'")
    reindex(indexed)
    # from the largest chunk id, not the row count (which is one lower now)
    assert read_json(indexed.vector_json)["next_chunk_id"] == N_CHUNKS


def test_schema_version_mismatch_refuses_to_open_until_reindex(indexed):
    for found in (0, 2, None):
        manifest = read_json(indexed.vector_json)
        if found is None:
            del manifest["schema_version"]
        else:
            manifest["schema_version"] = found
        write_json(indexed.vector_json, manifest)
        with pytest.raises(SchemaVersionError, match="semsearch reindex tiny"):
            VectorIndex(indexed)

        reindex(indexed)
        assert read_json(indexed.vector_json)["schema_version"] == 1
        assert VectorIndex(indexed).count() == N_CHUNKS


def test_bm25_schema_version_mismatch(indexed):
    manifest = read_json(indexed.bm25_json)
    manifest["schema_version"] = 0
    write_json(indexed.bm25_json, manifest)
    with pytest.raises(SchemaVersionError):
        BM25Index(indexed)
    reindex(indexed, bm25_only=True)
    assert BM25Index(indexed).count() == N_CHUNKS


def test_reindex_migrates_a_table_without_content_hash(indexed):
    table = open_table(indexed)
    table.drop_columns(["content_hash"])
    manifest = read_json(indexed.vector_json)
    manifest["schema_version"] = 0
    write_json(indexed.vector_json, manifest)

    report = reindex(indexed)
    assert report["migrated"] == ["content_hash"]
    assert "content_hash" in open_table(indexed).schema.names
    VectorIndex(indexed)  # opens again
    # an empty hash never matches, so the next upsert re-embeds the document
    counting = CountingEmbedder()
    settings = Settings(_env_file=None, chunk_words=16, chunk_overlap=4)
    d4 = {
        "doc_id": "d4",
        "title": "BM25",
        "text": "BM25 ranks documents by term frequency, inverse document "
        "frequency and length.",
        "source": "tech",
    }
    result = upsert(indexed, [d4], counting, settings=settings)
    assert result["upserted"] == 1 and len(counting.texts) == 1
