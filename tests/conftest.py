"""Suite-wide fixtures. Every test is offline: no network, no model downloads,
no real `claude` CLI. Retrieval runs on a tiny corpus with the hash embedder."""

from __future__ import annotations

import pytest
from corpus import write_corpus
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from semsearch import bm25, vector_index
from semsearch.collection import Collection
from semsearch.embed import HashEmbedder
from semsearch.ingest import embed, prepare
from semsearch.rerank import OverlapReranker
from semsearch.search import SearchEngine
from semsearch.sharding import shard_collection, split_corpus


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
def spans(monkeypatch):
    """Spans go to an in-memory exporter through a local provider (the global
    provider is left alone: it can only be set once per process)."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(
        trace, "get_tracer", lambda name, *a, **kw: provider.get_tracer(name, *a, **kw)
    )
    yield exporter, provider.get_tracer("tests")
    provider.shutdown()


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
    return build_collection(tiny, embedder)


@pytest.fixture
def engine(indexed, embedder):
    engine = SearchEngine(indexed, embedder, OverlapReranker())
    yield engine
    engine.close()


def build_collection(collection: Collection, embedder: HashEmbedder) -> Collection:
    """Chunk, embed and index a collection the way the ``indexed`` fixture does."""
    prepare(collection, chunk_words=16, chunk_overlap=4, shard_size=5)
    embed(collection, embedder)
    bm25.build(collection, heap_mb=16, threads=1)
    vector_index.build(collection)
    return collection


@pytest.fixture
def shard_collections(tiny, embedder) -> list[Collection]:
    """The tiny corpus split by doc_id into two shard collections, each built
    like ``indexed``: d1, d2, d6 and d7 on shard 0, the rest on shard 1."""
    shards = []
    for index in range(2):
        split_corpus(tiny, index, 2)
        shards.append(build_collection(shard_collection(tiny, index, 2), embedder))
    return shards
