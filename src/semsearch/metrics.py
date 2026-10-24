"""Ranking metrics, as BEIR / pytrec_eval define them.

- ``ndcg_at_k``: graded gain ``rel`` (not ``2^rel - 1``) and a ``log2(rank + 1)``
  discount, normalised by the ideal ordering of the judged documents.
- ``recall_at_k``: the share of relevant documents (``rel > 0``) in the top k.
- ``mrr_at_k``: 1 / rank of the first relevant document, 0 if none in the top k.

Every function takes one query's ranked doc ids and its qrels
(``{doc_id: relevance}``); ``mean_metrics`` averages over queries.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked: Sequence[str], qrels: dict[str, int], k: int) -> float:
    gains = [float(qrels.get(doc, 0)) for doc in ranked[:k]]
    ideal = sorted((float(r) for r in qrels.values() if r > 0), reverse=True)[:k]
    best = dcg(ideal)
    return dcg(gains) / best if best > 0 else 0.0


def recall_at_k(ranked: Sequence[str], qrels: dict[str, int], k: int) -> float:
    relevant = {doc for doc, rel in qrels.items() if rel > 0}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: Sequence[str], qrels: dict[str, int], k: int) -> float:
    for i, doc in enumerate(ranked[:k]):
        if qrels.get(doc, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def overlap_at_k(approx: Sequence, exact: Sequence, k: int) -> float:
    """ANN recall@k: the share of the exact top k that the approximate top k
    found (order ignored)."""
    truth = set(exact[:k])
    return len(truth & set(approx[:k])) / len(truth) if truth else 1.0


def mean_metrics(
    runs: dict[str, Sequence[str]], qrels: dict[str, dict[str, int]]
) -> dict[str, float]:
    """nDCG@10, recall@100, recall@10 and MRR@10 averaged over the queries in
    ``qrels`` (a query with no run counts as all zeros)."""
    names = ("ndcg@10", "recall@10", "recall@100", "mrr@10")
    totals = dict.fromkeys(names, 0.0)
    queries = [q for q, judged in qrels.items() if any(r > 0 for r in judged.values())]
    for query in queries:
        ranked = list(runs.get(query, []))
        judged = qrels[query]
        totals["ndcg@10"] += ndcg_at_k(ranked, judged, 10)
        totals["recall@10"] += recall_at_k(ranked, judged, 10)
        totals["recall@100"] += recall_at_k(ranked, judged, 100)
        totals["mrr@10"] += mrr_at_k(ranked, judged, 10)
    n = len(queries) or 1
    return {name: round(total / n, 4) for name, total in totals.items()}


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (``q`` in [0, 100]), like numpy's default."""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
