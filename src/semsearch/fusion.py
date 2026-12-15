"""Reciprocal rank fusion (Cormack, Clarke & Büttcher, SIGIR 2009), and the
merge of one retriever's lists from several shards.

``score(d) = Σ_r 1 / (k + rank_r(d))`` over the ranked lists ``r`` that contain
``d``, ranks starting at 1. It uses ranks only, so BM25 scores (unbounded) and
cosine similarities (in [-1, 1]) never need calibrating against each other.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from semsearch.hits import Hit

DEFAULT_K = 60


def rrf(
    ranked: dict[str, list[Hit]],
    *,
    k: int = DEFAULT_K,
    weights: dict[str, float] | None = None,
) -> list[Hit]:
    """Fuse named ranked lists into one, best first. Ties keep the order in
    which hits were first seen (the first list wins), so output is stable.

    Hits are matched by ``(shard, chunk_id)``: chunk ids are numbered per
    collection, so two shards can hold different chunks with the same id."""
    if k < 0:
        raise ValueError("k must be >= 0")
    fused: dict[tuple[str, int], Hit] = {}
    for name, hits in ranked.items():
        weight = (weights or {}).get(name, 1.0)
        for rank, hit in enumerate(hits, start=1):
            key = (hit.shard, hit.chunk_id)
            current = fused.get(key)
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
                    shard=hit.shard,
                )
                fused[key] = current
            elif not current.text and hit.text:
                current.text, current.title = hit.text, hit.title
            current.score += weight / (k + rank)
            current.ranks[name] = rank
            current.scores[name] = hit.score
    order = {key: i for i, key in enumerate(fused)}
    return sorted(
        fused.values(), key=lambda h: (-h.score, order[(h.shard, h.chunk_id)])
    )


def merge_by_score(
    name: str, lists: Sequence[list[Hit]], *, limit: int | None = None
) -> list[Hit]:
    """Merge one retriever's ranked lists from several shards into the list a
    single collection would have returned: best raw score first, ranks
    renumbered from 1 across all shards, cut to ``limit``.

    The raw score is ``hit.scores[name]`` (the cosine similarity for
    ``vector``, the BM25 score for ``bm25``). Ties keep the order of the lists,
    then each list's own order, so output is stable. The input hits are not
    changed."""
    entries = [
        (-hit.scores.get(name, hit.score), position, rank, hit)
        for position, hits in enumerate(lists)
        for rank, hit in enumerate(hits)
    ]
    entries.sort(key=lambda entry: entry[:3])
    if limit is not None:
        entries = entries[:limit]
    merged = []
    for rank, (negative, _, _, hit) in enumerate(entries, start=1):
        merged.append(
            replace(hit, score=-negative, ranks={name: rank}, scores={name: -negative})
        )
    return merged
