"""A tiny corpus written in the on-disk layout `semsearch download` produces."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from semsearch.datasets import collection_dir, write_qrels

DOCS = [
    # (doc_id, title, text, source)
    (
        "d1",
        "Python packaging",
        "uv installs Python packages and manages virtual environments quickly.",
        "tech",
    ),
    (
        "d2",
        "Rust ownership",
        "The borrow checker enforces ownership and lifetimes in Rust programs.",
        "tech",
    ),
    (
        "d3",
        "Vector search",
        "Approximate nearest neighbour search trades a little recall for much lower latency.",
        "tech",
    ),
    (
        "d4",
        "BM25",
        "BM25 ranks documents by term frequency, inverse document frequency and length.",
        "tech",
    ),
    (
        "d5",
        "Sourdough",
        "A sourdough starter ferments flour and water with wild yeast and bacteria.",
        "food",
    ),
    (
        "d6",
        "Espresso",
        "Espresso forces hot water through finely ground coffee at high pressure.",
        "food",
    ),
    (
        "d7",
        "Tomato sauce",
        "Simmer tomatoes with garlic, olive oil and basil for a simple pasta sauce.",
        "food",
    ),
    (
        "d8",
        "Photosynthesis",
        "Plants convert sunlight, water and carbon dioxide into glucose and oxygen.",
        "science",
    ),
    (
        "d9",
        "Black holes",
        "A black hole's gravity is so strong that not even light can escape it.",
        "science",
    ),
    (
        "d10",
        "Vaccines",
        "Vaccines train the immune system to recognise a pathogen without causing disease.",
        "science",
    ),
    (
        "d11",
        "Reciprocal rank fusion",
        "Reciprocal rank fusion combines ranked lists from keyword and vector retrieval.",
        "tech",
    ),
    (
        "d12",
        "Long document",
        " ".join(f"word{i}" for i in range(40))
        + " the finale mentions espresso coffee.",
        "misc",
    ),
]

QUERIES = [
    ("q1", "how does bm25 rank documents"),
    ("q2", "coffee brewing pressure"),
    ("q3", "plants sunlight glucose"),
]
QRELS = [("q1", "d4", 1), ("q2", "d6", 2), ("q2", "d12", 1), ("q3", "d8", 1)]


def write_corpus(data_dir: Path, name: str = "tiny") -> Path:
    out = collection_dir(data_dir, name)
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "doc_id": [d[0] for d in DOCS],
                "title": [d[1] for d in DOCS],
                "text": [d[2] for d in DOCS],
                "source": [d[3] for d in DOCS],
            }
        ),
        out / "corpus.parquet",
    )
    pq.write_table(
        pa.table(
            {"query_id": [q[0] for q in QUERIES], "text": [q[1] for q in QUERIES]}
        ),
        out / "queries.parquet",
    )
    write_qrels(out / "qrels.tsv", QRELS)
    return out
