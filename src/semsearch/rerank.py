"""Optional cross-encoder rerank after fusion.

A cross-encoder reads the query and a passage together, so it judges relevance
far better than either first-stage retriever, but it costs one model pass per
candidate. It only sees the top ``rerank_depth`` fused hits.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from semsearch.embed import pick_device


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class OverlapReranker:
    """Fraction of query words found in the passage. No model: for tests."""

    name = "overlap"
    _WORD = re.compile(r"[a-z0-9]+")

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        words = set(self._WORD.findall(query.lower()))
        if not words:
            return [0.0] * len(texts)
        return [
            len(words & set(self._WORD.findall(text.lower()))) / len(words)
            for text in texts
        ]


class CrossEncoderReranker:
    """sentence-transformers ``CrossEncoder`` on the GPU (``--extra gpu``)."""

    def __init__(self, model_name: str, *, device: str = "auto") -> None:
        from sentence_transformers import CrossEncoder

        self.device = pick_device(device)
        self.model = CrossEncoder(model_name, device=self.device, max_length=512)
        self.name = model_name

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self.model.predict(
            [(query, text) for text in texts], batch_size=64, show_progress_bar=False
        )
        return [float(s) for s in scores]


class FastEmbedReranker:
    """fastembed ``TextCrossEncoder`` (ONNX on the CPU)."""

    ALIASES = {"cross-encoder/ms-marco-MiniLM-L-6-v2": "Xenova/ms-marco-MiniLM-L-6-v2"}

    def __init__(self, model_name: str, *, threads: int | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(
            self.ALIASES.get(model_name, model_name), threads=threads or None
        )
        self.name = model_name

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self.model.rerank(query, list(texts), batch_size=64)]


def load_reranker(
    model_name: str, *, backend: str = "auto", device: str = "auto", threads: int = 4
) -> Reranker:
    if backend == "overlap" or model_name == "overlap":
        return OverlapReranker()
    if backend == "auto":
        try:
            import sentence_transformers  # noqa: F401

            backend = "sentence-transformers"
        except ImportError:
            backend = "fastembed"
    if backend == "sentence-transformers":
        return CrossEncoderReranker(model_name, device=device)
    if backend == "fastembed":
        return FastEmbedReranker(model_name, threads=threads)
    raise ValueError(f"unknown rerank backend {backend!r}")
