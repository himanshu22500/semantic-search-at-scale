from semsearch.search import SearchParams


def test_hybrid_finds_the_espresso_doc(engine):
    result = engine.search("espresso coffee pressure", SearchParams(k=3))
    assert result.hits[0].doc_id == "d6"
    assert set(result.hits[0].ranks) == {"bm25", "vector"}
