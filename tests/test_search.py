"""The query path: retrieval in each mode, fusion, rerank, grouping, paging.

Building the indexes is the slow part of each test, so a test checks every mode
on one engine where it can.
"""

from __future__ import annotations

import numpy as np
import pytest

from semsearch import vector_index
from semsearch.bm25 import keyword_query
from semsearch.config import Settings
from semsearch.embed import (
    BGE_QUERY_INSTRUCTION,
    HashEmbedder,
    load_embedder,
    passage_prefix,
    pick_device,
    query_prefix,
)
from semsearch.filters import Filters
from semsearch.rerank import OverlapReranker, load_reranker
from semsearch.search import (
    MODES,
    SearchEngine,
    SearchParams,
    open_engine,
    search_depth,
)

QUERY = "espresso coffee pressure"
# d6 leads the first-stage retrievers, but d5's text shares more query words
RERANK_QUERY = "espresso hot water flour yeast bacteria"
STAGES = {
    "bm25": {"bm25", "total"},
    "vector": {"embed", "ann", "total"},
    "hybrid": {"embed", "ann", "bm25", "fuse", "total"},
}


def search(engine, query=QUERY, **params):
    return engine.search(query, SearchParams(**params))


def chunk_ids(hits):
    return [h.chunk_id for h in hits]


# --- ranked hits ---------------------------------------------------------------- #


def test_every_mode_returns_ranked_hits(engine):
    for mode in MODES:
        hits = search(engine, mode=mode, k=5).hits
        assert 0 < len(hits) <= 5, mode
        assert hits[0].doc_id == "d6", mode
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True), mode
        assert len(set(chunk_ids(hits))) == len(hits), mode
        assert all(h.text and h.title and h.source for h in hits), mode


def test_single_retriever_ranks_are_consecutive(engine):
    for mode in ("bm25", "vector"):
        hits = search(engine, mode=mode, k=5).hits
        assert [h.ranks for h in hits] == [{mode: i} for i in range(1, len(hits) + 1)]
        assert all(h.scores[mode] == h.score for h in hits)


def test_bm25_only_returns_matching_chunks(engine):
    hits = search(engine, mode="bm25", k=10).hits
    assert {h.doc_id for h in hits} == {"d6", "d12"}  # the only "espresso"/"coffee"
    vector = search(engine, mode="vector", k=10).hits
    assert len(vector) == 10  # every chunk has a cosine score


def test_hybrid_records_both_retrievers(engine):
    hits = search(engine, mode="hybrid", k=15).hits
    assert set(hits[0].ranks) == {"bm25", "vector"}
    assert all(h.ranks and set(h.ranks) <= {"bm25", "vector"} for h in hits)
    assert any(set(h.ranks) == {"vector"} for h in hits)  # vector-only hits too
    top = hits[0]
    assert top.score == pytest.approx(
        1 / (60 + top.ranks["bm25"]) + 1 / (60 + top.ranks["vector"])
    )
    for h in hits:
        assert set(h.scores) == set(h.ranks)


def test_hybrid_ranks_match_the_single_retrievers(engine):
    hybrid = {h.chunk_id: h for h in search(engine, mode="hybrid", k=15).hits}
    for mode in ("bm25", "vector"):
        for h in search(engine, mode=mode, k=15).hits:
            assert hybrid[h.chunk_id].ranks[mode] == h.ranks[mode]


def test_rrf_k_changes_the_fused_scores(engine):
    a = search(engine, mode="hybrid", k=1, rrf_k=0).hits[0]
    assert a.score == pytest.approx(1 / a.ranks["bm25"] + 1 / a.ranks["vector"])


def test_sequential_engine_matches_the_parallel_one(indexed, embedder, engine):
    sequential = SearchEngine(indexed, embedder, parallel=False)
    try:
        for query in (QUERY, RERANK_QUERY):
            a = search(engine, query, mode="hybrid", k=10).hits
            b = search(sequential, query, mode="hybrid", k=10).hits
            assert chunk_ids(a) == chunk_ids(b)
            assert [h.score for h in a] == pytest.approx([h.score for h in b])
    finally:
        sequential.close()


# --- rerank --------------------------------------------------------------------- #


def test_rerank_reorders_by_the_reranker(engine):
    overlap = OverlapReranker()
    for mode in MODES:
        plain = search(engine, RERANK_QUERY, mode=mode, k=15).hits
        reranked = search(engine, RERANK_QUERY, mode=mode, k=15, rerank=True).hits
        assert plain[0].doc_id == "d6", mode
        assert reranked[0].doc_id == "d5", mode
        # a stable sort of the first-stage order by the reranker's score
        scores = overlap.score(RERANK_QUERY, [h.text for h in plain])
        order = sorted(range(len(plain)), key=lambda i: -scores[i])
        assert chunk_ids(reranked) == [plain[i].chunk_id for i in order], mode
        for h in reranked:
            assert h.score == h.scores["rerank"], mode
            assert h.score == overlap.score(RERANK_QUERY, [h.text])[0], mode
        assert [h.ranks["rerank"] for h in reranked] == list(
            range(1, len(reranked) + 1)
        )
        # the first-stage ranks are kept next to the rerank rank
        assert all(set(h.ranks) - {"rerank"} for h in reranked), mode


def test_reranked_results_stop_at_rerank_depth(engine):
    # a reranked query returns only the cross-encoder's list: a page is never a
    # mix of rerank scores and fused scores
    hits = search(
        engine, RERANK_QUERY, mode="hybrid", k=15, rerank=True, rerank_depth=3
    ).hits
    assert len(hits) == 3
    assert [h.ranks["rerank"] for h in hits] == [1, 2, 3]


def test_rerank_depth_reaches_past_a_small_page(engine):
    deep = search(
        engine, RERANK_QUERY, mode="vector", k=10, rerank=True, rerank_depth=10
    ).hits
    small = search(
        engine, RERANK_QUERY, mode="vector", k=2, rerank=True, rerank_depth=10
    ).hits
    assert chunk_ids(small) == chunk_ids(deep[:2])
    assert small[0].doc_id == "d5"


def test_reranked_pages_are_slices_of_one_ranking(engine):
    # pages of a reranked query never overlap or skip: each is a slice of the
    # same top-`rerank_depth` list
    params = {"mode": "vector", "rerank": True, "rerank_depth": 6}
    whole = chunk_ids(search(engine, "vector search", k=6, **params).hits)
    pages = [
        chunk_ids(search(engine, "vector search", k=3, offset=o, **params).hits)
        for o in (0, 3)
    ]
    flat = pages[0] + pages[1]
    assert len(set(flat)) == len(flat)
    assert flat == whole


def test_rerank_timing_and_no_reranker(engine, indexed, embedder):
    result = search(engine, RERANK_QUERY, mode="bm25", rerank=True)
    assert set(result.timings_ms) == STAGES["bm25"] | {"rerank"}
    bare = SearchEngine(indexed, embedder)  # no reranker: rerank=True is a no-op
    try:
        plain = search(bare, RERANK_QUERY, mode="bm25").hits
        asked = bare.search(RERANK_QUERY, SearchParams(mode="bm25", rerank=True))
        assert chunk_ids(asked.hits) == chunk_ids(plain)
        assert "rerank" not in asked.timings_ms
    finally:
        bare.close()


# --- grouping and pagination ---------------------------------------------------- #

MANY_CHUNKS = "word1 word14 word30 espresso"  # hits several chunks of d12


def test_group_by_doc_gives_unique_documents(engine):
    for mode in MODES:
        flat = search(engine, MANY_CHUNKS, mode=mode, k=10).hits
        doc_ids = [h.doc_id for h in flat]
        assert len(doc_ids) > len(set(doc_ids)), mode  # d12 appears repeatedly
        grouped = search(engine, MANY_CHUNKS, mode=mode, k=10, group_by_doc=True).hits
        assert len({h.doc_id for h in grouped}) == len(grouped), mode
        # each document keeps its best-ranked chunk
        best = {}
        for h in flat:
            best.setdefault(h.doc_id, h.chunk_id)
        assert all(best.get(h.doc_id, h.chunk_id) == h.chunk_id for h in grouped)


def test_pages_do_not_overlap_and_concatenate_to_one_page(engine):
    for mode in MODES:
        query = MANY_CHUNKS if mode == "bm25" else QUERY
        whole = chunk_ids(search(engine, query, mode=mode, k=9).hits)
        pages = [
            chunk_ids(search(engine, query, mode=mode, k=3, offset=o).hits)
            for o in (0, 3, 6)
        ]
        flat = [c for page in pages for c in page]
        assert len(flat) == len(set(flat)), mode
        assert flat == whole, mode
        assert len(whole) >= 5, mode


def test_page_past_the_end_is_empty(engine):
    for mode in MODES:
        assert search(engine, mode=mode, k=5, offset=1000).hits == [], mode


def test_grouped_pages(engine):
    whole = search(engine, MANY_CHUNKS, mode="hybrid", k=6, group_by_doc=True).hits
    first = search(engine, MANY_CHUNKS, mode="hybrid", k=3, group_by_doc=True).hits
    second = search(
        engine, MANY_CHUNKS, mode="hybrid", k=3, offset=3, group_by_doc=True
    ).hits
    assert chunk_ids(first + second) == chunk_ids(whole)


# --- timings, edge-case queries, parameters ------------------------------------- #


def test_timings_have_the_stage_keys(engine):
    for mode in MODES:
        result = search(engine, mode=mode)
        assert set(result.timings_ms) == STAGES[mode], mode
        assert all(
            isinstance(ms, float) and ms >= 0 for ms in result.timings_ms.values()
        )
        # (each value is rounded to 1 µs, hence the small tolerance)
        stages = [v for k, v in result.timings_ms.items() if k != "total"]
        assert result.timings_ms["total"] >= max(stages) - 0.01
        if mode != "hybrid":  # hybrid stages overlap in time
            assert result.timings_ms["total"] >= sum(stages) - 0.01


def test_empty_or_punctuation_query_in_bm25(engine):
    for query in ("", "   ", "?!", "...", "(-)", "\"'"):
        result = search(engine, query, mode="bm25")
        assert result.hits == [], query
        assert "bm25" in result.timings_ms


def test_keyword_query_strips_syntax():
    assert keyword_query("title:foo AND (") == "title foo and"
    assert keyword_query('"Espresso" -coffee +OR*') == "espresso coffee or"
    assert keyword_query("?!") == ""


SYNTAX_QUERIES = (
    "title:foo AND (",
    "text:espresso",
    '"unbalanced quote',
    "espresso^10 OR [a TO z]",
    "-espresso",
    "doc_id:d1",
    "n_words:>3",
)


def test_user_text_is_never_parsed_as_query_syntax(engine):
    for query in SYNTAX_QUERIES:
        hits = search(engine, query, mode="bm25").hits  # no parse error
        plain = search(engine, keyword_query(query), mode="bm25").hits
        assert chunk_ids(hits) == chunk_ids(plain), query


def test_field_and_negation_syntax_is_ignored(engine):
    # "-espresso" is not an exclusion and "doc_id:d1" is not a field query
    assert search(engine, "-espresso", mode="bm25").hits[0].doc_id == "d6"
    assert search(engine, "text:espresso", mode="bm25").hits[0].doc_id == "d6"
    assert search(engine, "doc_id:d1", mode="bm25").hits == []


def test_exact_and_ann_agree_on_a_flat_index(engine):
    assert engine.vector.has_ann is False
    for query in (QUERY, RERANK_QUERY):
        ann = search(engine, query, mode="vector", k=10).hits
        exact = search(engine, query, mode="vector", k=10, exact=True).hits
        assert chunk_ids(ann) == chunk_ids(exact)
        assert [h.score for h in ann] == pytest.approx([h.score for h in exact])


def test_ann_index_probing_every_partition_matches_exact(indexed, embedder):
    manifest = vector_index.build(
        indexed, index_type="IVF_FLAT", num_partitions=2, force_ann=True
    )
    assert (manifest["index_type"], manifest["num_partitions"]) == ("IVF_FLAT", 2)
    engine = SearchEngine(indexed, embedder)
    try:
        assert engine.vector.has_ann is True
        for query in (QUERY, RERANK_QUERY):
            ann = search(engine, query, mode="vector", k=10, nprobes=2).hits
            exact = search(engine, query, mode="vector", k=10, exact=True).hits
            # equal scores may tie in either order; the distinct top 3 may not
            assert [h.score for h in ann] == pytest.approx(
                [h.score for h in exact], abs=1e-4
            )
            assert chunk_ids(ann)[:3] == chunk_ids(exact)[:3]
        food = search(
            engine, QUERY, mode="vector", k=5, nprobes=2, filters=Filters(source="food")
        ).hits
        assert food and {h.source for h in food} == {"food"}
    finally:
        engine.close()
    with pytest.raises(ValueError, match="index_type"):
        vector_index.create_ann_index(indexed, index_type="HNSW")


def test_vector_scores_are_cosine_similarities(engine, embedder):
    hits = search(engine, mode="vector", k=3).hits
    query = embedder.embed_queries([QUERY])[0]
    for h in hits:
        doc = embedder.embed_documents([f"{h.title}. {h.text}"])[0]
        assert h.score == pytest.approx(float(np.dot(query, doc)), abs=1e-2)


def test_bad_mode_raises(engine):
    with pytest.raises(ValueError, match="mode"):
        search(engine, mode="semantic")


def test_engine_without_an_embedder_is_bm25_only(indexed):
    engine = SearchEngine(indexed, None)
    try:
        assert engine.vector is None
        assert search(engine, mode="bm25").hits[0].doc_id == "d6"
        with pytest.raises(RuntimeError, match="embedder"):
            search(engine, mode="vector")
    finally:
        engine.close()


def test_result_to_dict(engine):
    result = search(engine, mode="hybrid", k=2)
    body = result.to_dict()
    assert set(body) == {"hits", "timings_ms"}
    assert body["hits"][0]["doc_id"] == "d6"
    assert set(body["hits"][0]) == {
        "chunk_id",
        "doc_id",
        "chunk_no",
        "title",
        "text",
        "source",
        "n_words",
        "score",
        "ranks",
        "scores",
    }


# --- retrieval alone (what a shard answers) ------------------------------------- #


def test_search_depth():
    assert search_depth(SearchParams(k=10, candidates=100)) == 100
    assert search_depth(SearchParams(k=10, offset=995, candidates=100)) == 1005
    assert search_depth(SearchParams(rerank=True, rerank_depth=300)) == 300
    assert search_depth(SearchParams(rerank=False, rerank_depth=300)) == 100


def test_retrieve_returns_each_retrievers_list_unfused(engine):
    params = SearchParams(mode="hybrid", candidates=6, k=3)
    retrieval = engine.retrieve(QUERY, params)
    assert list(retrieval.lists) == ["bm25", "vector"]  # fusion order
    for name in ("bm25", "vector"):
        alone = search(engine, mode=name, k=6, candidates=6).hits
        assert chunk_ids(retrieval.lists[name]) == chunk_ids(alone), name
        assert [h.ranks for h in retrieval.lists[name]] == [
            {name: r} for r in range(1, len(alone) + 1)
        ]
    assert set(retrieval.timings_ms) == {"embed", "ann", "bm25", "total"}


@pytest.mark.parametrize("mode", ["bm25", "vector"])
def test_retrieve_runs_one_retriever_per_single_mode(engine, mode):
    retrieval = engine.retrieve(QUERY, SearchParams(mode=mode), depth=4)
    assert list(retrieval.lists) == [mode]
    # BM25 returns only the chunks that contain a query word (two here)
    assert len(retrieval.lists[mode]) == (2 if mode == "bm25" else 4)
    assert set(retrieval.timings_ms) == STAGES[mode]


def test_retrieve_applies_filters_and_depth(engine):
    params = SearchParams(mode="hybrid", filters=Filters(source=["food"]))
    retrieval = engine.retrieve(QUERY, params, depth=2)
    for hits in retrieval.lists.values():
        assert 0 < len(hits) <= 2
        assert {h.source for h in hits} == {"food"}
    body = retrieval.to_dict()
    assert set(body) == {"lists", "timings_ms"}
    assert set(body["lists"]["bm25"][0]) >= {"chunk_id", "doc_id", "ranks", "scores"}


def test_retrieve_rejects_a_bad_mode(engine):
    with pytest.raises(ValueError, match="mode"):
        engine.retrieve(QUERY, SearchParams(mode="semantic"))


def test_open_engine_loads_the_collections_embedder(indexed):
    settings = Settings(_env_file=None, rerank_backend="overlap")
    engine = open_engine(indexed, settings=settings, rerank=True)
    try:
        assert isinstance(engine.embedder, HashEmbedder)
        assert engine.embedder.name == "hash-64"
        assert isinstance(engine.reranker, OverlapReranker)
        assert search(engine, mode="hybrid", k=1).hits[0].doc_id == "d6"
    finally:
        engine.close()
    bm25_only = open_engine(indexed, settings=settings, with_vectors=False)
    try:
        assert bm25_only.embedder is None and bm25_only.reranker is None
    finally:
        bm25_only.close()


# --- embedders and rerankers ---------------------------------------------------- #


def test_hash_embedder_is_deterministic_and_normalised():
    embedder = HashEmbedder(32)
    a = embedder.embed_documents(["Espresso coffee", "espresso   COFFEE!"])
    assert a.shape == (2, 32) and a.dtype == np.float32
    np.testing.assert_allclose(a[0], a[1])  # case and punctuation ignored
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, rtol=1e-6)
    np.testing.assert_allclose(embedder.embed_queries(["Espresso coffee"])[0], a[0])
    assert embedder.embed_documents([]).shape == (0, 32)
    # no words: a zero vector, not NaNs
    assert not np.isnan(embedder.embed_documents(["?!"])).any()


def test_hash_embedder_ranks_shared_words_higher():
    embedder = HashEmbedder(64)
    q = embedder.embed_queries(["espresso coffee"])[0]
    near, far = embedder.embed_documents(["coffee and espresso", "rust lifetimes"])
    assert np.dot(q, near) > np.dot(q, far)


@pytest.mark.parametrize(
    ("model", "query", "passage"),
    [
        ("BAAI/bge-small-en-v1.5", BGE_QUERY_INSTRUCTION, ""),
        ("BAAI/bge-base-en-v1.5", BGE_QUERY_INSTRUCTION, ""),
        ("BAAI/bge-m3", "", ""),
        ("intfloat/e5-small-v2", "query: ", "passage: "),
        ("sentence-transformers/all-MiniLM-L6-v2", "", ""),
    ],
)
def test_model_prefixes(model, query, passage):
    assert query_prefix(model) == query
    assert passage_prefix(model) == passage


def test_load_embedder_hash():
    assert load_embedder("hash-16").dim == 16
    assert load_embedder("hash-16").name == "hash-16"
    hashed = load_embedder("BAAI/bge-small-en-v1.5", backend="hash")
    assert isinstance(hashed, HashEmbedder) and hashed.dim == 64
    with pytest.raises(ValueError, match="backend"):
        load_embedder("some/model", backend="nope")
    assert pick_device("cpu") == "cpu"


def test_overlap_reranker_and_loader():
    reranker = OverlapReranker()
    assert reranker.score(
        "Espresso coffee", ["espresso!", "coffee espresso", "tea"]
    ) == [
        0.5,
        1.0,
        0.0,
    ]
    assert reranker.score("?!", ["anything", "else"]) == [0.0, 0.0]
    assert reranker.score("q", []) == []
    assert isinstance(load_reranker("overlap"), OverlapReranker)
    assert isinstance(load_reranker("any/model", backend="overlap"), OverlapReranker)
    with pytest.raises(ValueError, match="backend"):
        load_reranker("any/model", backend="nope")
