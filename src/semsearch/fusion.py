"""Reciprocal rank fusion (Cormack, Clarke & Büttcher, SIGIR 2009).

``score(d) = Σ_r 1 / (k + rank_r(d))`` over the ranked lists ``r`` that contain
``d``, ranks starting at 1. It uses ranks only, so BM25 scores (unbounded) and
cosine similarities (in [-1, 1]) never need calibrating against each other.
"""

from __future__ import annotations

from semsearch.hits import Hit

DEFAULT_K = 60


def rrf(
    ranked: dict[str, list[Hit]],
    *,
    k: int = DEFAULT_K,
    weights: dict[str, float] | None = None,
) -> list[Hit]:
    """Fuse named ranked lists into one, best first. Ties keep the order in
    which hits were first seen (the first list wins), so output is stable."""
    if k < 0:
        raise ValueError("k must be >= 0")
    fused: dict[int, Hit] = {}
    for name, hits in ranked.items():
        weight = (weights or {}).get(name, 1.0)
        for rank, hit in enumerate(hits, start=1):
            current = fused.get(hit.chunk_id)
            if current is None:
                current = Hit(
                    chunk_id=hit.chunk_id,
                    doc_id=hit.doc_id,
                    chunk_no=hit.chunk_no,
                    title=hit.title,
                    text=hit.text,
                    source=hit.source,
                    n_words=hit.n_words,
                    score=0.0,
                )
                fused[hit.chunk_id] = current
            elif not current.text and hit.text:
                current.text, current.title = hit.text, hit.title
            current.score += weight / (k + rank)
            current.ranks[name] = rank
            current.scores[name] = hit.score
    order = {chunk_id: i for i, chunk_id in enumerate(fused)}
    return sorted(fused.values(), key=lambda h: (-h.score, order[h.chunk_id]))
