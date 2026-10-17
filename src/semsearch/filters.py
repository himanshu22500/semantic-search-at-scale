"""Metadata filters, pushed down into both indexes.

A filter is applied inside each retriever (LanceDB prefilter, tantivy boolean
clause) rather than after retrieval, so a selective filter still returns a full
page of results instead of whatever survived from an unfiltered top-k.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class Filters(BaseModel):
    source: list[str] = Field(default_factory=list, description="any of these sources")
    doc_id: list[str] = Field(default_factory=list, description="any of these docs")
    min_words: int | None = Field(default=None, ge=0)
    max_words: int | None = Field(default=None, ge=0)

    @field_validator("source", "doc_id", mode="before")
    @classmethod
    def _split(cls, value):
        if value is None:
            return []
        if isinstance(value, str):
            return [v.strip() for v in value.split(",") if v.strip()]
        return value

    def empty(self) -> bool:
        return not (
            self.source
            or self.doc_id
            or self.min_words is not None
            or self.max_words is not None
        )


def _sql_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def to_sql(filters: Filters | None) -> str | None:
    """A LanceDB ``where`` clause, or ``None`` for no filter."""
    if filters is None or filters.empty():
        return None
    clauses = []
    if filters.source:
        clauses.append(f"source IN ({', '.join(map(_sql_str, filters.source))})")
    if filters.doc_id:
        clauses.append(f"doc_id IN ({', '.join(map(_sql_str, filters.doc_id))})")
    if filters.min_words is not None:
        clauses.append(f"n_words >= {int(filters.min_words)}")
    if filters.max_words is not None:
        clauses.append(f"n_words <= {int(filters.max_words)}")
    return " AND ".join(clauses)


def to_tantivy(filters: Filters | None, schema) -> list:
    """Tantivy clauses that must all match; each scores 0 so BM25 is unchanged."""
    if filters is None or filters.empty():
        return []
    from tantivy import FieldType, Query

    clauses = []
    if filters.source:
        clauses.append(Query.term_set_query(schema, "source", filters.source))
    if filters.doc_id:
        clauses.append(Query.term_set_query(schema, "doc_id", filters.doc_id))
    if filters.min_words is not None or filters.max_words is not None:
        clauses.append(
            Query.range_query(
                schema,
                "n_words",
                FieldType.Integer,
                filters.min_words,
                filters.max_words,
            )
        )
    return [Query.const_score_query(clause, 0.0) for clause in clauses]
