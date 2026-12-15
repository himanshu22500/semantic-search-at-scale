"""Reciprocal rank fusion, checked against hand-computed scores, and the merge
of one retriever's lists from several shards."""

from __future__ import annotations

import pytest

from semsearch.fusion import DEFAULT_K, merge_by_score, rrf
from semsearch.hits import Hit


def hit(chunk_id: int, score: float = 0.0, text: str = "", **kw) -> Hit:
    return Hit(chunk_id=chunk_id, doc_id=f"d{chunk_id}", score=score, text=text, **kw)


def ids(hits: list[Hit]) -> list[int]:
    return [h.chunk_id for h in hits]


def test_default_k_is_60():
    assert DEFAULT_K == 60


def test_rrf_scores_match_hand_computation():
    a = [hit(1, 9.0), hit(2, 8.0), hit(3, 7.0)]
    b = [hit(3, 0.9), hit(1, 0.8)]
    fused = rrf({"a": a, "b": b})

    # 1: 1/61 + 1/62 = 0.03252...   3: 1/63 + 1/61 = 0.03227...   2: 1/62
    assert ids(fused) == [1, 3, 2]
    by_id = {h.chunk_id: h for h in fused}
    assert by_id[1].score == pytest.approx(1 / 61 + 1 / 62)
    assert by_id[3].score == pytest.approx(1 / 63 + 1 / 61)
    assert by_id[2].score == pytest.approx(1 / 62)


def test_rrf_records_each_lists_rank_and_raw_score():
    a = [hit(1, 9.0), hit(2, 8.0), hit(3, 7.0)]
    b = [hit(3, 0.9), hit(1, 0.8)]
    by_id = {h.chunk_id: h for h in rrf({"bm25": a, "vector": b})}
    assert by_id[1].ranks == {"bm25": 1, "vector": 2}
    assert by_id[1].scores == {"bm25": 9.0, "vector": 0.8}
    assert by_id[3].ranks == {"bm25": 3, "vector": 1}
    assert by_id[3].scores == {"bm25": 7.0, "vector": 0.9}
    assert by_id[2].ranks == {"bm25": 2}
    assert by_id[2].scores == {"bm25": 8.0}


def test_rrf_does_not_mutate_the_input_hits():
    a = [hit(1, 9.0)]
    rrf({"a": a, "b": [hit(1, 0.5)]})
    assert a[0].score == 9.0
    assert a[0].ranks == {} and a[0].scores == {}


def test_rrf_keeps_metadata_from_the_first_list():
    a = [hit(7, title="T", text="body", source="tech", chunk_no=2, n_words=5)]
    (fused,) = rrf({"a": a})
    assert (fused.doc_id, fused.chunk_no, fused.title, fused.text) == (
        "d7",
        2,
        "T",
        "body",
    )
    assert (fused.source, fused.n_words) == ("tech", 5)


def test_ties_keep_first_seen_order():
    # Both 1/61: the first list's hit comes first, whichever list is named first.
    assert ids(rrf({"a": [hit(1)], "b": [hit(2)]})) == [1, 2]
    assert ids(rrf({"b": [hit(2)], "a": [hit(1)]})) == [2, 1]
    # Mirrored ranks also tie (1/61 + 1/62 each).
    assert ids(rrf({"a": [hit(1), hit(2)], "b": [hit(2), hit(1)]})) == [1, 2]
    assert ids(rrf({"a": [hit(5), hit(4), hit(3)]})) == [5, 4, 3]


def test_weights_scale_each_lists_contribution():
    a = [hit(1), hit(2)]
    b = [hit(2), hit(1)]
    fused = rrf({"a": a, "b": b}, weights={"b": 2.0})
    by_id = {h.chunk_id: h for h in fused}
    # 2: 1/62 + 2/61 beats 1: 1/61 + 2/62; an unweighted list counts 1.0
    assert by_id[2].score == pytest.approx(1 / 62 + 2 / 61)
    assert by_id[1].score == pytest.approx(1 / 61 + 2 / 62)
    assert ids(fused) == [2, 1]


def test_zero_weight_ignores_a_list_but_keeps_its_ranks():
    fused = rrf({"a": [hit(1)], "b": [hit(2)]}, weights={"b": 0.0})
    assert ids(fused) == [1, 2]
    assert fused[1].score == 0.0
    assert fused[1].ranks == {"b": 1}


def test_custom_k():
    fused = rrf({"a": [hit(1), hit(2)]}, k=0)
    assert [h.score for h in fused] == pytest.approx([1.0, 0.5])
    fused = rrf({"a": [hit(1)], "b": [hit(1)]}, k=10)
    assert fused[0].score == pytest.approx(2 / 11)


def test_negative_k_raises():
    with pytest.raises(ValueError):
        rrf({"a": [hit(1)]}, k=-1)


def test_text_is_filled_from_a_later_list():
    a = [hit(1, text="", title="")]  # e.g. a retriever that returns ids only
    b = [hit(1, text="the passage", title="The title")]
    (fused,) = rrf({"a": a, "b": b})
    assert fused.text == "the passage"
    assert fused.title == "The title"


def test_text_from_the_first_list_is_kept():
    a = [hit(1, text="first")]
    b = [hit(1, text="second")]
    (fused,) = rrf({"a": a, "b": b})
    assert fused.text == "first"


def test_empty_inputs():
    assert rrf({}) == []
    assert rrf({"a": [], "b": []}) == []
    assert ids(rrf({"a": [], "b": [hit(3)]})) == [3]


# --- shards --------------------------------------------------------------------- #


def shard_hit(shard: str, chunk_id: int, score: float, name: str = "vector") -> Hit:
    return Hit(
        chunk_id=chunk_id,
        doc_id=f"{shard}-d{chunk_id}",
        score=score,
        ranks={name: chunk_id + 1},
        scores={name: score},
        shard=shard,
    )


def keys(hits: list[Hit]) -> list[tuple[str, int]]:
    return [(h.shard, h.chunk_id) for h in hits]


def test_rrf_keeps_equal_chunk_ids_from_different_shards_apart():
    # Chunk ids are numbered per collection: s0's chunk 1 is not s1's chunk 1.
    a = [shard_hit("s0", 1, 0.9), shard_hit("s1", 1, 0.8)]
    b = [shard_hit("s1", 1, 0.7, "bm25")]
    fused = rrf({"vector": a, "bm25": b})
    assert keys(fused) == [("s1", 1), ("s0", 1)]
    by_key = {(h.shard, h.chunk_id): h for h in fused}
    assert by_key[("s1", 1)].ranks == {"vector": 2, "bm25": 1}
    assert by_key[("s0", 1)].ranks == {"vector": 1}
    assert by_key[("s1", 1)].score == pytest.approx(1 / 62 + 1 / 61)


def test_merge_by_score_orders_all_shards_by_raw_score():
    s0 = [shard_hit("s0", 0, 0.9), shard_hit("s0", 1, 0.5), shard_hit("s0", 2, 0.1)]
    s1 = [shard_hit("s1", 0, 0.7), shard_hit("s1", 1, 0.6)]
    merged = merge_by_score("vector", [s0, s1])
    assert keys(merged) == [("s0", 0), ("s1", 0), ("s1", 1), ("s0", 1), ("s0", 2)]
    # ranks are renumbered across shards; scores are the raw retriever scores
    assert [h.ranks for h in merged] == [{"vector": r} for r in range(1, 6)]
    assert [h.score for h in merged] == [0.9, 0.7, 0.6, 0.5, 0.1]
    assert [h.scores["vector"] for h in merged] == [0.9, 0.7, 0.6, 0.5, 0.1]


def test_merge_by_score_cuts_to_the_limit():
    s0 = [shard_hit("s0", i, 1.0 - i / 10) for i in range(5)]
    s1 = [shard_hit("s1", i, 0.95 - i / 10) for i in range(5)]
    merged = merge_by_score("vector", [s0, s1], limit=3)
    assert keys(merged) == [("s0", 0), ("s1", 0), ("s0", 1)]


def test_merge_by_score_ties_keep_shard_then_rank_order():
    s0 = [shard_hit("s0", 0, 0.5, "bm25"), shard_hit("s0", 1, 0.5, "bm25")]
    s1 = [shard_hit("s1", 0, 0.5, "bm25")]
    merged = merge_by_score("bm25", [s1, s0])
    assert keys(merged) == [("s1", 0), ("s0", 0), ("s0", 1)]


def test_merge_by_score_does_not_change_the_input():
    s0 = [shard_hit("s0", 3, 0.4)]
    merged = merge_by_score("vector", [[shard_hit("s1", 0, 0.9)], s0])
    assert merged[1].ranks == {"vector": 2}
    assert s0[0].ranks == {"vector": 4}
    assert merged[1] is not s0[0]


def test_merge_by_score_falls_back_to_the_hit_score():
    hits = [
        Hit(chunk_id=1, doc_id="a", score=0.2),
        Hit(chunk_id=2, doc_id="b", score=0.8),
    ]
    assert [h.chunk_id for h in merge_by_score("x", [hits])] == [2, 1]


def test_merge_by_score_of_nothing():
    assert merge_by_score("bm25", []) == []
    assert merge_by_score("bm25", [[], []]) == []


def test_merge_then_fuse_equals_fusing_one_collection():
    """Per-retriever lists split across shards, merged by score, then fused,
    give the ranking that fusing the unsplit lists gives."""
    vector = [(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.6), (4, 0.5), (5, 0.4)]
    bm25 = [(4, 12.0), (2, 9.0), (0, 7.5), (5, 3.0), (1, 2.0)]
    owner = {0: "s0", 1: "s1", 2: "s1", 3: "s0", 4: "s1", 5: "s0"}

    def hits(rows, name, shard=None):
        return [
            Hit(
                chunk_id=c,
                doc_id=f"d{c}",
                score=s,
                ranks={name: i},
                scores={name: s},
                shard=owner[c] if shard else "",
            )
            for i, (c, s) in enumerate(rows, start=1)
            if shard is None or owner[c] == shard
        ]

    single = rrf({"bm25": hits(bm25, "bm25"), "vector": hits(vector, "vector")})
    merged = {
        name: merge_by_score(name, [hits(rows, name, "s0"), hits(rows, name, "s1")])
        for name, rows in (("bm25", bm25), ("vector", vector))
    }
    sharded = rrf(merged)
    assert [h.doc_id for h in sharded] == [h.doc_id for h in single]
    assert [h.score for h in sharded] == pytest.approx([h.score for h in single])
    assert [h.ranks for h in sharded] == [h.ranks for h in single]


def test_hit_to_dict_names_the_shard_only_in_sharded_search():
    assert "shard" not in Hit(chunk_id=1, doc_id="a").to_dict()
    assert Hit(chunk_id=1, doc_id="a", shard="s1").to_dict()["shard"] == "s1"
