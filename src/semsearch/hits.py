"""The unit every retriever returns and every later stage passes on."""

from __future__ import annotations

from dataclasses import dataclass, field

FIELDS = ("chunk_id", "doc_id", "chunk_no", "title", "text", "source", "n_words")


@dataclass
class Hit:
    chunk_id: int
    doc_id: str
    chunk_no: int = 0
    title: str = ""
    text: str = ""
    source: str = ""
    n_words: int = 0
    score: float = 0.0
    # Rank (1-based) and raw score from each stage that saw this hit, e.g.
    # {"bm25": 3, "vector": 1}: shows why a fused result ranks where it does.
    ranks: dict[str, int] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    # The shard that returned this hit, in sharded search; empty otherwise.
    # ``chunk_id`` is unique within a collection, so across shards a chunk is
    # identified by ``(shard, chunk_id)``.
    shard: str = ""

    def to_dict(self) -> dict:
        data = {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "chunk_no": self.chunk_no,
            "title": self.title,
            "text": self.text,
            "source": self.source,
            "n_words": self.n_words,
            "score": self.score,
            "ranks": self.ranks,
            "scores": self.scores,
        }
        if self.shard:
            data["shard"] = self.shard
        return data


def dedupe_docs(hits: list[Hit]) -> list[Hit]:
    """Keep the best-ranked chunk of each document (hits are already ranked)."""
    seen: set[str] = set()
    kept = []
    for hit in hits:
        if hit.doc_id not in seen:
            seen.add(hit.doc_id)
            kept.append(hit)
    return kept
