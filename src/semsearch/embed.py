"""Text embedding backends behind one small interface.

- ``SentenceTransformerEmbedder``: PyTorch on the Apple GPU (MPS) or CUDA, in
  fp16 on the GPU. The fast path for bulk ingestion (``--extra gpu``).
- ``FastEmbedEmbedder``: ONNX Runtime on the CPU. No PyTorch; the default when
  the ``gpu`` extra isn't installed.
- ``HashEmbedder``: deterministic feature hashing of words. No model at all; it
  is what the offline tests use, and it still ranks texts that share words
  close together, so retrieval tests mean something.

All embedders return L2-normalised float32 rows, so cosine similarity is a dot
product.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np

# BGE models retrieve better when short queries carry this instruction
# (passages are embedded without it). See the BAAI/bge-*-v1.5 model cards.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray: ...


def query_prefix(model_name: str) -> str:
    lowered = model_name.lower()
    if "bge" in lowered and "-en" in lowered:
        return BGE_QUERY_INSTRUCTION
    if "e5" in lowered:
        return "query: "
    return ""


def passage_prefix(model_name: str) -> str:
    return "passage: " if "e5" in model_name.lower() else ""


def _normalise_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class HashEmbedder:
    """Bag-of-words feature hashing into ``dim`` buckets, with signed hashes."""

    _WORD = re.compile(r"[a-z0-9]+")

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def _embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for word in self._WORD.findall(text.lower()):
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            vector[value % self.dim] += 1.0 if (value >> 63) & 1 else -1.0
        return vector

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise_rows(np.stack([self._embed(t) for t in texts]))

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed_documents(texts)


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class SentenceTransformerEmbedder:
    def __init__(
        self, model_name: str, *, device: str = "auto", batch_size: int = 128
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.device = pick_device(device)
        self.model = SentenceTransformer(model_name, device=self.device)
        if self.device in ("mps", "cuda"):
            # fp16 roughly triples throughput on the M-series GPU; retrieval
            # quality is unchanged at the precision cosine scores need.
            self.model = self.model.half()
        self.name = model_name
        get_dim = getattr(self.model, "get_embedding_dimension", None) or (
            self.model.get_sentence_embedding_dimension
        )
        self.dim = int(get_dim() or 0)
        self.batch_size = batch_size
        self._query_prefix = query_prefix(model_name)
        self._passage_prefix = passage_prefix(model_name)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return _normalise_rows(vectors)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self._passage_prefix + t for t in texts])

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self._query_prefix + t for t in texts])


class FastEmbedEmbedder:
    def __init__(
        self, model_name: str, *, batch_size: int = 128, threads: int | None = None
    ) -> None:
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name, threads=threads or None)
        self.name = model_name
        self.batch_size = batch_size
        probe = next(iter(self.model.embed(["probe"], batch_size=1)))
        self.dim = int(len(probe))
        self._query_prefix = query_prefix(model_name)
        self._passage_prefix = passage_prefix(model_name)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows = list(self.model.embed(list(texts), batch_size=self.batch_size))
        return _normalise_rows(np.stack(rows))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self._passage_prefix + t for t in texts])

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self._query_prefix + t for t in texts])


def _has_sentence_transformers() -> bool:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return False
    return True


def load_embedder(
    model_name: str,
    *,
    backend: str = "auto",
    device: str = "auto",
    batch_size: int = 128,
    threads: int = 4,
) -> Embedder:
    """The embedder for ``backend``; ``auto`` prefers the GPU path."""
    if backend == "hash" or model_name.startswith("hash-"):
        dim = int(model_name.split("-", 1)[1]) if model_name.startswith("hash-") else 64
        return HashEmbedder(dim)
    if backend == "auto":
        backend = (
            "sentence-transformers" if _has_sentence_transformers() else "fastembed"
        )
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(
            model_name, device=device, batch_size=batch_size
        )
    if backend == "fastembed":
        return FastEmbedEmbedder(model_name, batch_size=batch_size, threads=threads)
    raise ValueError(f"unknown embedding backend {backend!r}")
