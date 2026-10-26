"""Suite-wide fixtures. Every test is offline: no network, no model downloads,
no real `claude` CLI. Retrieval runs on a tiny corpus with the hash embedder."""

from __future__ import annotations

import pytest

from corpus import write_corpus
from semsearch import bm25, vector_index
from semsearch.collection import Collection
from semsearch.embed import HashEmbedder
from semsearch.ingest import embed, prepare
from semsearch.rerank import OverlapReranker
from semsearch.search import SearchEngine


@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path_factory):
    # Any LLM call a test forgot to fake fails fast instead of running the
    # signed-in Claude Code CLI on the developer's machine.
    missing = tmp_path_factory.getbasetemp() / "no-claude-in-tests"
    monkeypatch.setenv("SEMSEARCH_CLAUDE_BIN", str(missing))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from semsearch.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def tiny(data_dir) -> Collection:
    """The tiny corpus, downloaded-layout only (not chunked or indexed)."""
    write_corpus(data_dir, "tiny")
    return Collection.open(data_dir, "tiny")


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder(64)


@pytest.fixture
def indexed(tiny, embedder) -> Collection:
    """The tiny corpus chunked, embedded and indexed (BM25 + LanceDB flat)."""
    prepare(tiny, chunk_words=16, chunk_overlap=4, shard_size=5)
    embed(tiny, embedder)
    bm25.build(tiny, heap_mb=16, threads=1)
    vector_index.build(tiny)
    return tiny


@pytest.fixture
def engine(indexed, embedder):
    engine = SearchEngine(indexed, embedder, OverlapReranker())
    yield engine
    engine.close()
