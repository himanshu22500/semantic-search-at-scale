"""Routing documents to shards by doc_id, and splitting a corpus into shards."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from corpus import DOCS
from typer.testing import CliRunner

from semsearch.collection import Collection, read_json
from semsearch.sharding import (
    ROUTING,
    check_position,
    doc_key,
    jump_hash,
    parse_shard,
    shard_collection,
    shard_collection_name,
    shard_for,
    split_corpus,
)

# --- routing ---------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("key", "buckets", "expected"),
    # the reference vectors published with the go-jump implementation
    [
        (1, 1, 0),
        (42, 57, 43),
        (0xDEAD10CC, 1, 0),
        (0xDEAD10CC, 666, 361),
        (256, 1024, 520),
    ],
)
def test_jump_hash_matches_the_reference_vectors(key, buckets, expected):
    assert jump_hash(key, buckets) == expected


def test_routing_is_stable_across_runs_and_machines():
    # Golden values: a change here re-routes every document of every sharded
    # collection already built. Don't update them; add a new routing instead.
    assert doc_key("d1") == 18218061836255162919
    two = {d: shard_for(d, 2) for d in ("d1", "d3", "d6", "d12", "n1", "7067032")}
    assert two == {"d1": 0, "d3": 1, "d6": 0, "d12": 1, "n1": 1, "7067032": 0}
    four = {d: shard_for(d, 4) for d in ("d1", "d3", "d4", "d5", "n1", "msmarco-0")}
    assert four == {"d1": 0, "d3": 3, "d4": 2, "d5": 1, "n1": 3, "msmarco-0": 1}
    assert [shard_for(d, 16) for d in ("d1", "d2", "d4", "d5")] == [10, 4, 12, 14]
    assert ROUTING == "jump-hash(blake2b-64(doc_id))"


def test_routing_spreads_documents_evenly():
    counts = Counter(shard_for(f"doc-{i}", 4) for i in range(8000))
    assert set(counts) == {0, 1, 2, 3}
    assert all(1800 <= n <= 2200 for n in counts.values()), counts


def test_adding_a_shard_moves_only_what_the_new_shard_takes():
    ids = [f"doc-{i}" for i in range(5000)]
    moved = [d for d in ids if shard_for(d, 4) != shard_for(d, 5)]
    assert all(shard_for(d, 5) == 4 for d in moved)
    assert 0.15 < len(moved) / len(ids) < 0.25  # about 1/5


def test_one_shard_owns_everything():
    assert {shard_for(f"x{i}", 1) for i in range(100)} == {0}
    with pytest.raises(ValueError):
        jump_hash(1, 0)


@pytest.mark.parametrize(
    ("value", "expected"), [("0/4", (0, 4)), (" 3/4 ", (3, 4)), ("0/1", (0, 1))]
)
def test_parse_shard(value, expected):
    assert parse_shard(value) == expected


@pytest.mark.parametrize("value", ["4/4", "-1/4", "1/0", "1", "a/b", "1/2/3", ""])
def test_parse_shard_rejects(value):
    with pytest.raises(ValueError, match="shard"):
        parse_shard(value)


def test_shard_collection_names():
    assert shard_collection_name("msmarco-1m", 2, 4) == "msmarco-1m-shard-2-of-4"
    source = Collection(name="tiny", root=Path("/d/tiny"))
    shard = shard_collection(source, 1, 2)
    assert (shard.name, str(shard.root)) == (
        "tiny-shard-1-of-2",
        "/d/tiny-shard-1-of-2",
    )


# --- splitting a corpus ----------------------------------------------------------- #


def corpus_ids(collection: Collection) -> list[str]:
    return pq.read_table(collection.corpus).column("doc_id").to_pylist()


def test_split_partitions_the_corpus_by_doc_id(tiny):
    owned = []
    for index in range(3):
        manifest = split_corpus(tiny, index, 3)
        shard = shard_collection(tiny, index, 3)
        ids = corpus_ids(shard)
        assert all(shard_for(d, 3) == index for d in ids)
        assert manifest == read_json(shard.shard_json)
        assert manifest["source"] == "tiny"
        assert (manifest["index"], manifest["count"]) == (index, 3)
        assert manifest["routing"] == ROUTING
        assert (manifest["n_docs"], manifest["source_docs"]) == (len(ids), len(DOCS))
        owned += ids
    assert sorted(owned) == sorted(d[0] for d in DOCS)  # disjoint and complete


def test_split_keeps_every_column(tiny):
    split_corpus(tiny, 0, 2)
    shard = shard_collection(tiny, 0, 2)
    table = pq.read_table(shard.corpus)
    source = pq.read_table(tiny.corpus)
    assert table.schema.names == source.schema.names
    rows = {r["doc_id"]: r for r in table.to_pylist()}
    for row in source.to_pylist():
        if row["doc_id"] in rows:
            assert rows[row["doc_id"]] == row


def test_split_fills_an_empty_source_with_the_collection_name(tiny):
    pq.write_table(
        pa.table(
            {
                "doc_id": ["a", "b", "c", "d"],
                "title": ["", "", "", ""],
                "text": ["x", "y", "z", "w"],
                "source": ["", None, "web", ""],
            }
        ),
        tiny.corpus,
    )
    sources = {}
    for index in range(2):
        split_corpus(tiny, index, 2)
        table = pq.read_table(shard_collection(tiny, index, 2).corpus).to_pylist()
        sources |= {r["doc_id"]: r["source"] for r in table}
    assert sources == {"a": "tiny", "b": "tiny", "c": "web", "d": "tiny"}


def test_split_is_skipped_when_done_and_redone_with_force(tiny):
    first = split_corpus(tiny, 1, 2)
    shard = shard_collection(tiny, 1, 2)
    mtime = shard.corpus.stat().st_mtime_ns
    assert split_corpus(tiny, 1, 2) == first
    assert shard.corpus.stat().st_mtime_ns == mtime
    split_corpus(tiny, 1, 2, force=True)
    assert corpus_ids(shard) == [d for d in corpus_ids(tiny) if shard_for(d, 2) == 1]


def test_split_needs_the_source_corpus(data_dir):
    with pytest.raises(FileNotFoundError, match="semsearch download"):
        split_corpus(Collection.open(data_dir, "missing"), 0, 2)


def test_check_position(tiny):
    split_corpus(tiny, 1, 2)
    shard = shard_collection(tiny, 1, 2)
    check_position(shard, 1, 2)
    with pytest.raises(ValueError, match="built as shard 1/2"):
        check_position(shard, 0, 2)
    with pytest.raises(ValueError, match="built as shard 1/2"):
        check_position(shard, 1, 3)
    check_position(tiny, 0, 5)  # not a split shard: accepted anywhere
    manifest = read_json(shard.shard_json)
    shard.shard_json.write_text(json.dumps(manifest | {"routing": "modulo"}))
    with pytest.raises(ValueError, match="routing"):
        check_position(shard, 1, 2)


def test_collection_info_names_the_shard(tiny):
    assert "shard" not in tiny.info()
    split_corpus(tiny, 0, 2)
    info = shard_collection(tiny, 0, 2).info()
    assert info["shard"]["source"] == "tiny"
    assert info["name"] == "tiny-shard-0-of-2"


# --- the CLI ------------------------------------------------------------------------ #


@pytest.fixture
def cli_env(data_dir):
    return {
        "SEMSEARCH_DATA_DIR": str(data_dir),
        "SEMSEARCH_EMBED_BACKEND": "hash",
        "SEMSEARCH_EMBED_MODEL": "hash-64",
        "SEMSEARCH_CHUNK_WORDS": "16",
        "SEMSEARCH_CHUNK_OVERLAP": "4",
    }


def test_build_with_shard_builds_one_shard_collection(tiny, data_dir, cli_env):
    from semsearch.cli import app

    runner = CliRunner()
    result = runner.invoke(app, ["build", "tiny", "--shard", "1/2"], env=cli_env)
    assert result.exit_code == 0, result.output
    assert "tiny-shard-1-of-2" in result.output
    shard = Collection.open(data_dir, "tiny-shard-1-of-2")
    owned = [d[0] for d in DOCS if shard_for(d[0], 2) == 1]
    assert read_json(shard.chunks_json)["n_docs"] == len(owned)
    assert read_json(shard.vector_json)["rows"] == read_json(shard.bm25_json)["docs"]
    assert not Collection.open(data_dir, "tiny-shard-0-of-2").root.exists()

    found = runner.invoke(
        app,
        ["search", "tiny-shard-1-of-2", "word3 espresso", "--mode", "bm25", "--json"],
        env=cli_env,
    )
    assert found.exit_code == 0, found.output
    assert {h["doc_id"] for h in json.loads(found.output)["hits"]} <= set(owned)


def test_ingest_and_index_take_the_shard_option(tiny, data_dir, cli_env):
    from semsearch.cli import app

    runner = CliRunner()
    ingested = runner.invoke(app, ["ingest", "tiny", "--shard", "0/2"], env=cli_env)
    assert ingested.exit_code == 0, ingested.output
    indexed = runner.invoke(
        app, ["index", "tiny", "--shard", "0/2", "--no-vector"], env=cli_env
    )
    assert indexed.exit_code == 0, indexed.output
    shard = Collection.open(data_dir, "tiny-shard-0-of-2")
    assert read_json(shard.embeddings_json)["complete"] is True
    assert read_json(shard.bm25_json)["docs"] > 0


def test_a_bad_shard_option_fails_before_any_work(tiny, data_dir, cli_env):
    from semsearch.cli import app

    result = CliRunner().invoke(app, ["build", "tiny", "--shard", "2/2"], env=cli_env)
    assert result.exit_code != 0
    assert "0 <= i < N" in result.output
    assert not (data_dir / "collections" / "tiny-shard-2-of-2").exists()


# --- the CLI over a shard map ----------------------------------------------------- #

SHARDS = "tiny-shard-0-of-2,tiny-shard-1-of-2"


@pytest.fixture
def shard_env(shard_collections, cli_env):
    return cli_env | {"SEMSEARCH_RERANK_BACKEND": "overlap"}


def test_search_with_shards(shard_env):
    from semsearch.cli import app

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["search", "--shards", SHARDS, "espresso coffee pressure", "--json"],
        env=shard_env,
    )
    assert result.exit_code == 0, result.output
    body = json.loads(result.output)
    assert body["partial"] is False
    assert [s["name"] for s in body["shards"]] == SHARDS.split(",")
    assert body["hits"][0]["doc_id"] == "d6"
    assert all(
        h["shard"] == SHARDS.split(",")[shard_for(h["doc_id"], 2)] for h in body["hits"]
    )

    text = runner.invoke(
        app,
        ["search", "--shards", SHARDS, "espresso", "--mode", "bm25", "--rerank"],
        env=shard_env,
    )
    assert text.exit_code == 0, text.output
    assert " tiny-shard-0-of-2 [d6] " in text.output
    assert "shard tiny-shard-1-of-2: ok in " in text.output
    assert "partial" not in text.output


def test_search_with_shards_takes_only_the_query(shard_env):
    from semsearch.cli import app

    result = CliRunner().invoke(
        app, ["search", "tiny", "espresso", "--shards", SHARDS], env=shard_env
    )
    assert result.exit_code != 0
    assert "pass only the query" in result.output
    missing = CliRunner().invoke(app, ["search", "tiny"], env=shard_env)
    assert missing.exit_code != 0
    assert "pass a collection name and the query" in missing.output


def test_search_fails_when_too_few_shards_answer(shard_env, monkeypatch):
    from semsearch.cli import app

    def fail(self, *args):
        raise RuntimeError("index files missing")

    monkeypatch.setattr("semsearch.router.LocalShard.retrieve", fail)
    result = CliRunner().invoke(
        app, ["search", "--shards", SHARDS, "espresso"], env=shard_env
    )
    assert result.exit_code == 1
    assert "0 of 2 shards answered" in result.output


def test_upsert_and_delete_with_shards(shard_env, tmp_path):
    from semsearch.cli import app

    docs = tmp_path / "docs.jsonl"
    docs.write_text(
        "\n".join(
            json.dumps({"doc_id": f"n{i}", "text": f"quokka marsupial {i}"})
            for i in range(5)
        )
    )
    runner = CliRunner()
    upserted = runner.invoke(
        app, ["upsert", "--shards", SHARDS, str(docs), "--batch", "2"], env=shard_env
    )
    assert upserted.exit_code == 0, upserted.output
    assert json.loads(upserted.output)["upserted"] == 5
    for index, name in enumerate(SHARDS.split(",")):
        found = runner.invoke(
            app,
            ["search", name, "quokka marsupial", "--mode", "bm25", "--json"],
            env=shard_env,
        )
        hits = {h["doc_id"] for h in json.loads(found.output)["hits"]}
        assert hits == {f"n{i}" for i in range(5) if shard_for(f"n{i}", 2) == index}

    deleted = runner.invoke(
        app, ["delete", "--shards", SHARDS, "n0", "n1", "nope"], env=shard_env
    )
    assert deleted.exit_code == 0, deleted.output
    assert json.loads(deleted.output)["deleted_docs"] == 2
    assert json.loads(deleted.output)["missing_docs"] == 1
