"""Ranking metrics against hand-computed values (BEIR / pytrec_eval style)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from semsearch.metrics import (
    dcg,
    mean_metrics,
    mrr_at_k,
    ndcg_at_k,
    overlap_at_k,
    percentile,
    recall_at_k,
)


def test_dcg_uses_linear_gain_and_log2_discount():
    assert dcg([]) == 0.0
    assert dcg([3, 2, 1]) == pytest.approx(3 / 1 + 2 / math.log2(3) + 1 / 2)


def test_ndcg_with_graded_relevance():
    qrels = {"d1": 1, "d3": 2, "d4": 1}
    ranked = ["d1", "d2", "d3"]
    # DCG: 1/log2(2) + 0 + 2/log2(4) = 2
    # IDCG over the judged gains [2, 1, 1]: 2 + 1/log2(3) + 1/2
    expected = 2 / (2 + 1 / math.log2(3) + 0.5)
    assert ndcg_at_k(ranked, qrels, 3) == pytest.approx(expected)
    assert ndcg_at_k(ranked, qrels, 3) == pytest.approx(0.63878, abs=1e-5)


def test_ndcg_truncates_both_the_run_and_the_ideal_at_k():
    qrels = {"d1": 1, "d3": 2}
    # top 1 is d1 (gain 1) while the ideal top 1 has gain 2
    assert ndcg_at_k(["d1", "d3"], qrels, 1) == pytest.approx(0.5)
    # a relevant document beyond k earns nothing
    assert ndcg_at_k(["x", "d3"], qrels, 1) == 0.0


def test_ndcg_perfect_and_empty():
    qrels = {"a": 3, "b": 2, "c": 1}
    assert ndcg_at_k(["a", "b", "c", "x"], qrels, 10) == pytest.approx(1.0)
    assert ndcg_at_k([], qrels, 10) == 0.0
    assert ndcg_at_k(["a"], {}, 10) == 0.0
    # zero-relevance judgments never enter the ideal ordering
    assert ndcg_at_k(["a"], {"a": 1, "z": 0}, 10) == pytest.approx(1.0)


def test_ndcg_reordering_lowers_the_score():
    qrels = {"a": 2, "b": 1}
    best = ndcg_at_k(["a", "b"], qrels, 10)
    swapped = ndcg_at_k(["b", "a"], qrels, 10)
    assert best == pytest.approx(1.0)
    expected = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert swapped == pytest.approx(expected)


def test_recall_at_k():
    qrels = {"a": 1, "b": 2, "c": 0}
    ranked = ["a", "x", "c", "b"]
    assert recall_at_k(ranked, qrels, 1) == pytest.approx(0.5)
    assert recall_at_k(ranked, qrels, 3) == pytest.approx(0.5)  # c is not relevant
    assert recall_at_k(ranked, qrels, 4) == pytest.approx(1.0)
    assert recall_at_k(ranked, {"c": 0}, 4) == 0.0  # nothing relevant
    assert recall_at_k([], qrels, 10) == 0.0


def test_recall_ignores_duplicates_in_the_run():
    assert recall_at_k(["a", "a", "a"], {"a": 1, "b": 1}, 3) == pytest.approx(0.5)


def test_mrr_at_k():
    qrels = {"c": 1, "z": 0}
    assert mrr_at_k(["c"], qrels, 10) == 1.0
    assert mrr_at_k(["z", "x", "c"], qrels, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(["z", "x", "c"], qrels, 2) == 0.0  # first hit past k
    assert mrr_at_k([], qrels, 10) == 0.0


def test_overlap_at_k():
    assert overlap_at_k([1, 2, 3], [3, 2, 4], 3) == pytest.approx(2 / 3)
    assert overlap_at_k([3, 2, 1], [1, 2, 3], 3) == 1.0  # order ignored
    assert overlap_at_k([1, 2, 9], [1, 2, 3, 4], 2) == 1.0  # only the top k
    assert overlap_at_k([5], [], 10) == 1.0  # nothing to find


def test_mean_metrics_skips_queries_without_positive_judgments():
    qrels = {
        "q1": {"a": 1},
        "q2": {"b": 1},
        "q3": {"c": 0},  # judged, but nothing relevant: not counted
    }
    runs = {"q1": ["a"], "q2": ["x", "b"], "q3": ["c"]}
    means = mean_metrics(runs, qrels)
    assert set(means) == {"ndcg@10", "recall@10", "recall@100", "mrr@10"}
    assert means["ndcg@10"] == round((1 + 1 / math.log2(3)) / 2, 4)
    assert means["mrr@10"] == 0.75
    assert means["recall@10"] == 1.0
    assert means["recall@100"] == 1.0


def test_mean_metrics_counts_a_query_without_a_run_as_zero():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    means = mean_metrics({"q1": ["a"]}, qrels)
    assert means == {"ndcg@10": 0.5, "recall@10": 0.5, "recall@100": 0.5, "mrr@10": 0.5}


def test_mean_metrics_recall_at_100_sees_deeper_than_10():
    run = [f"x{i}" for i in range(50)] + ["a"]
    means = mean_metrics({"q": run}, {"q": {"a": 1}})
    assert means["recall@10"] == 0.0
    assert means["recall@100"] == 1.0
    assert means["mrr@10"] == 0.0


def test_mean_metrics_with_no_judged_queries_is_all_zero():
    assert mean_metrics({"q": ["a"]}, {}) == dict.fromkeys(
        ("ndcg@10", "recall@10", "recall@100", "mrr@10"), 0.0
    )


@pytest.mark.parametrize("q", [0, 1, 25, 50, 90, 95, 99, 99.9, 100])
def test_percentile_matches_numpy(q):
    values = list(np.random.default_rng(7).exponential(scale=20.0, size=37))
    assert percentile(values, q) == pytest.approx(float(np.percentile(values, q)))


def test_percentile_small_inputs():
    assert percentile([], 50) == 0.0
    assert percentile([4.0], 99) == 4.0
    assert percentile([1.0, 2.0], 50) == pytest.approx(1.5)
    # input order doesn't matter
    assert percentile([3, 1, 2], 50) == 2
