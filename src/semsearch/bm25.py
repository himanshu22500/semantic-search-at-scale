"""The keyword index: BM25 with tantivy (Rust, embedded, on disk).

Text and title are indexed with tantivy's English stemmer. ``source`` and
``doc_id`` are indexed whole (``raw``) and ``n_words`` as an integer, so
metadata filters are exact term / range clauses inside the same query.
"""

from __future__ import annotations

import re
import shutil
import time
from collections.abc import Iterable, Iterator

import pyarrow as pa

from semsearch.collection import (
    SCHEMA_VERSION,
    Collection,
    check_schema,
    read_json,
    write_json,
)
from semsearch.filters import Filters, to_tantivy
from semsearch.hits import FIELDS, Hit

_WORD = re.compile(r"\w+", re.UNICODE)


def _schema():
    import tantivy

    builder = tantivy.SchemaBuilder()
    builder.add_integer_field("chunk_id", stored=True, indexed=True, fast=True)
    builder.add_text_field("doc_id", stored=True, tokenizer_name="raw")
    builder.add_integer_field("chunk_no", stored=True)
    builder.add_text_field("title", stored=True, tokenizer_name="en_stem")
    builder.add_text_field("text", stored=True, tokenizer_name="en_stem")
    builder.add_text_field("source", stored=True, tokenizer_name="raw")
    builder.add_integer_field("n_words", stored=True, indexed=True, fast=True)
    return builder.build()


def add_rows(writer, tables: Iterable[pa.Table]) -> int:
    """Add chunk rows (any table with the ``FIELDS`` columns) to a writer."""
    import tantivy

    n = 0
    for table in tables:
        columns = table.to_pydict()
        for i in range(table.num_rows):
            writer.add_document(
                tantivy.Document(
                    chunk_id=int(columns["chunk_id"][i]),
                    doc_id=str(columns["doc_id"][i]),
                    chunk_no=int(columns["chunk_no"][i]),
                    title=columns["title"][i] or "",
                    text=columns["text"][i] or "",
                    source=columns["source"][i] or "",
                    n_words=int(columns["n_words"][i]),
                )
            )
            n += 1
    return n


def build(
    collection: Collection,
    *,
    heap_mb: int = 256,
    threads: int = 2,
    rows: Iterator[pa.Table] | None = None,
) -> dict:
    """Build the index from the chunk shards, or from ``rows`` (``reindex``
    passes the LanceDB table's rows: the system of record after updates)."""
    import tantivy

    if collection.bm25_dir.exists():
        shutil.rmtree(collection.bm25_dir)
    collection.bm25_dir.mkdir(parents=True)
    index = tantivy.Index(_schema(), path=str(collection.bm25_dir))
    writer = index.writer(heap_size=heap_mb * 1_000_000, num_threads=threads)
    started = time.perf_counter()
    n = add_rows(
        writer, rows if rows is not None else collection.iter_chunks(list(FIELDS))
    )
    writer.commit()
    writer.wait_merging_threads()
    seconds = time.perf_counter() - started
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "docs": n,
        "seconds": round(seconds, 2),
        "docs_per_sec": round(n / seconds, 1) if seconds else 0.0,
        "disk_bytes": sum(
            p.stat().st_size for p in collection.bm25_dir.rglob("*") if p.is_file()
        ),
    }
    write_json(collection.bm25_json, manifest)
    return manifest


def keyword_query(text: str) -> str:
    """The query as plain lower-case words: user text is never parsed as
    tantivy query syntax (``AND``, ``field:``, quotes, brackets)."""
    return " ".join(_WORD.findall(text.lower()))


class BM25Index:
    def __init__(self, collection: Collection) -> None:
        import tantivy

        self.collection = collection
        check_schema(read_json(collection.bm25_json), "bm25", collection.name)
        self.index = tantivy.Index.open(str(collection.bm25_dir))
        self.schema = self.index.schema
        self.searcher = self.index.searcher()

    def refresh(self) -> None:
        """See commits made since the index was opened (upserts, deletes)."""
        self.index.reload()
        self.searcher = self.index.searcher()

    def count(self) -> int:
        return int(self.searcher.num_docs)

    def search(
        self, query: str, k: int = 10, *, filters: Filters | None = None
    ) -> list[Hit]:
        from tantivy import Occur, Query

        words = keyword_query(query)
        if not words:
            return []
        parsed, _errors = self.index.parse_query_lenient(words, ["title", "text"])
        clauses = to_tantivy(filters, self.schema)
        if clauses:
            parsed = Query.boolean_query(
                [(Occur.Must, parsed)] + [(Occur.Must, c) for c in clauses]
            )
        result = self.searcher.search(parsed, k)
        hits = []
        for rank, (score, address) in enumerate(result.hits, start=1):
            doc = self.searcher.doc(address).to_dict()
            hits.append(
                Hit(
                    chunk_id=int(doc["chunk_id"][0]),
                    doc_id=doc["doc_id"][0],
                    chunk_no=int(doc["chunk_no"][0]),
                    title=(doc.get("title") or [""])[0],
                    text=(doc.get("text") or [""])[0],
                    source=(doc.get("source") or [""])[0],
                    n_words=int(doc["n_words"][0]),
                    score=float(score),
                    ranks={"bm25": rank},
                    scores={"bm25": float(score)},
                )
            )
        return hits
