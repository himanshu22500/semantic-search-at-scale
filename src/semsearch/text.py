"""Normalising and chunking document text."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACE = re.compile(r"\s+")


def normalise(text: str | None) -> str:
    """NFKC-normalise, drop control characters, collapse whitespace.

    MS MARCO in particular carries mojibake and stray control bytes; this keeps
    both the BM25 tokenizer and the embedding model's input clean.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


@dataclass(frozen=True, slots=True)
class Chunk:
    doc_id: str
    chunk_no: int  # position of the chunk within its document
    title: str
    text: str
    n_words: int


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Split ``text`` into windows of ``size`` words that overlap by ``overlap``.

    A text no longer than ``size`` words is one chunk. The last window is never
    a tiny tail: it ends at the last word and keeps ``size`` words when it can.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step = size - overlap
    chunks: list[str] = []
    start = 0
    while True:
        end = start + size
        if end >= len(words):
            chunks.append(" ".join(words[max(0, len(words) - size) :]))
            break
        chunks.append(" ".join(words[start:end]))
        start += step
    return chunks


def chunk_document(
    doc_id: str, title: str | None, text: str | None, *, size: int, overlap: int
) -> Iterator[Chunk]:
    """Normalise and chunk one document. A document with no text yields its
    title as the only chunk, and nothing at all if both are empty."""
    title = normalise(title)
    body = normalise(text)
    pieces = chunk_words(body, size, overlap) or ([title] if title else [])
    for no, piece in enumerate(pieces):
        yield Chunk(
            doc_id=str(doc_id),
            chunk_no=no,
            title=title,
            text=piece,
            n_words=len(piece.split()),
        )


def embedding_input(title: str, text: str) -> str:
    """What the embedding model sees for a chunk: the title gives context to
    every chunk of a long document."""
    if title and title != text:
        return f"{title}. {text}"
    return text
