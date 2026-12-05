"""Metadata filters: their SQL / tantivy forms, and filtered search in every mode.

In the tiny corpus (chunk_words=16, overlap=4) d1-d11 are one chunk of at most
13 words each; d12 is 45 words, so four 16-word chunks.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from semsearch.bm25 import _schema
from semsearch.filters import Filters, to_sql, to_tantivy
from semsearch.search import MODES, SearchParams

# --- the Filters model ---------------------------------------------------------- #


def test_comma_strings_are_split_and_trimmed():
    filters = Filters(source="tech, food,, ", doc_id=" d1 ,d2")
    assert filters.source == ["tech", "food"]
    assert filters.doc_id == ["d1", "d2"]


def test_lists_and_none_are_accepted():
    assert Filters(source=["a", "b"]).source == ["a", "b"]
    assert Filters(source=None, doc_id=None).source == []


def test_empty():
    assert Filters().empty()
    assert Filters(source="").empty()
    assert not Filters(source="tech").empty()
    assert not Filters(doc_id=["d1"]).empty()
    # 0 is a real bound, not "unset"
    assert not Filters(min_words=0).empty()
    assert not Filters(max_words=0).empty()


@pytest.mark.parametrize("field", ["min_words", "max_words"])
def test_negative_word_bounds_are_rejected(field):
    with pytest.raises(ValidationError):
        Filters(**{field: -1})


# --- to_sql --------------------------------------------------------------------- #


def test_to_sql_is_none_without_a_filter():
    assert to_sql(None) is None
    assert to_sql(Filters()) is None


def test_to_sql_in_lists():
    assert to_sql(Filters(source=["tech"])) == "source IN ('tech')"
    assert to_sql(Filters(doc_id="d1,d2")) == "doc_id IN ('d1', 'd2')"


def test_to_sql_quotes_single_quotes():
    sql = to_sql(Filters(source=["o'brien", "x"]))
    assert sql == "source IN ('o''brien', 'x')"
    # an injection attempt stays inside one string literal
    sql = to_sql(Filters(doc_id=["') OR 1=1 --"]))
    assert sql == "doc_id IN (''') OR 1=1 --')"


def test_to_sql_ranges_and_conjunction_order():
    assert to_sql(Filters(min_words=3)) == "n_words >= 3"
    assert to_sql(Filters(max_words=10)) == "n_words <= 10"
    assert to_sql(Filters(source="tech", doc_id="d1", min_words=0, max_words=10)) == (
        "source IN ('tech') AND doc_id IN ('d1') AND n_words >= 0 AND n_words <= 10"
    )


# --- to_tantivy ----------------------------------------------------------------- #


@pytest.fixture(scope="module")
def schema():
    return _schema()


def test_to_tantivy_empty(schema):
    assert to_tantivy(None, schema) == []
    assert to_tantivy(Filters(), schema) == []


@pytest.mark.parametrize(
    ("filters", "n"),
    [
        (Filters(source="tech"), 1),
        (Filters(doc_id="d1,d2"), 1),
        (Filters(min_words=3), 1),
        (Filters(max_words=3), 1),
        (Filters(min_words=3, max_words=9), 1),  # one range clause, both bounds
        (Filters(source="tech", doc_id="d1"), 2),
        (Filters(source="tech", doc_id="d1", min_words=1, max_words=2), 3),
    ],
)
def test_to_tantivy_clause_count(schema, filters, n):
    assert len(to_tantivy(filters, schema)) == n


# --- filtered search through the engine ------------------------------------------ #
# Each test runs every mode on one engine: building the index is the slow part.


def _search(engine, query, mode, filters, k=20):
    return engine.search(query, SearchParams(k=k, mode=mode, filters=filters)).hits


def test_source_filter(engine):
    for mode in MODES:
        hits = _search(engine, "espresso coffee water", mode, Filters(source="food"))
        assert hits, mode
        assert {h.source for h in hits} == {"food"}, mode
        assert hits[0].doc_id == "d6", mode


def test_source_filter_with_several_values(engine):
    for mode in MODES:
        hits = _search(
            engine, "espresso coffee water", mode, Filters(source="food,misc")
        )
        sources = {h.source for h in hits}
        assert sources <= {"food", "misc"}, mode
        assert "misc" in sources, mode  # d12 mentions espresso coffee


def test_filter_is_pushed_down_not_applied_after_retrieval(engine):
    # d6 outranks d12 unfiltered; with k=1 a post-filter would return nothing
    for mode in MODES:
        hits = _search(engine, "espresso coffee", mode, Filters(source="misc"), k=1)
        assert [h.doc_id for h in hits] == ["d12"], mode


def test_min_words(engine):
    for mode in MODES:
        hits = _search(engine, "espresso coffee", mode, Filters(min_words=15))
        assert hits, mode
        assert all(h.n_words >= 15 for h in hits), mode
        assert {h.doc_id for h in hits} == {"d12"}, mode


def test_max_words(engine):
    for mode in MODES:
        hits = _search(engine, "espresso coffee", mode, Filters(max_words=14))
        assert hits, mode
        assert all(h.n_words <= 14 for h in hits), mode
        assert "d12" not in {h.doc_id for h in hits}, mode
        assert hits[0].doc_id == "d6", mode


def test_word_bounds_are_inclusive(engine):
    # d9 is the only 14-word chunk
    only_d9 = Filters(min_words=14, max_words=14)
    for mode in MODES:
        hits = _search(engine, "black hole gravity light", mode, only_d9)
        assert [h.doc_id for h in hits] == ["d9"], mode


def test_doc_id_filter(engine):
    for mode in MODES:
        hits = _search(engine, "espresso coffee", mode, Filters(doc_id="d12"))
        assert hits and {h.doc_id for h in hits} == {"d12"}, mode
        assert len(hits) == len({h.chunk_id for h in hits}), mode


def test_combined_filters(engine):
    filters = Filters(source="tech,food", max_words=11)
    for mode in MODES:
        hits = _search(engine, "espresso coffee bm25 rust", mode, filters)
        assert hits, mode
        assert all(h.source in {"tech", "food"} and h.n_words <= 11 for h in hits)


def test_filters_matching_nothing(engine):
    for mode in MODES:
        for filters in (Filters(source="nope"), Filters(source="o'brien")):
            assert _search(engine, "espresso", mode, filters) == [], mode


def test_filters_do_not_change_bm25_scores(engine):
    plain = _search(engine, "espresso coffee", "bm25", None)
    filtered = _search(engine, "espresso coffee", "bm25", Filters(source="food"))
    by_id = {h.chunk_id: h.score for h in plain}
    assert filtered
    for h in filtered:
        assert h.score == pytest.approx(by_id[h.chunk_id])
