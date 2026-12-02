"""Text normalisation and word-window chunking."""

from __future__ import annotations

import pytest

from semsearch.text import (
    Chunk,
    chunk_document,
    chunk_words,
    embedding_input,
    normalise,
)


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


# --- normalise ------------------------------------------------------------------ #


@pytest.mark.parametrize("empty", [None, "", "   ", "\t\n"])
def test_normalise_empty_inputs(empty):
    assert normalise(empty) == ""


def test_normalise_applies_nfkc():
    # ligature, full-width letters, circled digit, superscript, non-breaking space
    assert normalise("ﬁle") == "file"
    assert normalise("ＡＢＣ") == "ABC"
    assert normalise("① x²") == "1 x2"
    assert normalise("a b") == "a b"


def test_normalise_composes_decomposed_accents():
    decomposed = "café"  # e + combining acute
    assert normalise(decomposed) == "café"


def test_normalise_replaces_control_characters_with_spaces():
    assert normalise("a\x00b\x07c\x1fd\x7fe") == "a b c d e"
    # a control byte between words never glues them together
    assert normalise("hello\x00world") == "hello world"


def test_normalise_collapses_and_strips_whitespace():
    assert normalise("  a \t b\n\n c\r\n  ") == "a b c"
    assert normalise("a\x0b\x0cb") == "a b"


def test_normalise_is_idempotent():
    messy = "  ﬁne\x00  dining ① "
    once = normalise(messy)
    assert normalise(once) == once


# --- chunk_words ---------------------------------------------------------------- #


def test_short_text_is_one_chunk():
    assert chunk_words("one two three", size=5, overlap=2) == ["one two three"]
    # exactly `size` words is still one chunk
    assert chunk_words(words(5), size=5, overlap=2) == [words(5)]


def test_short_text_whitespace_is_collapsed():
    assert chunk_words("  one \n two\tthree ", size=5, overlap=1) == ["one two three"]


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_text_has_no_chunks(text):
    assert chunk_words(text, size=5, overlap=1) == []


def test_window_and_overlap_arithmetic():
    # 12 words, size 5, overlap 2 -> step 3: windows start at 0, 3, 6, and the
    # window that would run past the end is pulled back to the last 5 words.
    chunks = chunk_words(words(12), size=5, overlap=2)
    assert chunks == [
        "w0 w1 w2 w3 w4",
        "w3 w4 w5 w6 w7",
        "w6 w7 w8 w9 w10",
        "w7 w8 w9 w10 w11",
    ]


def test_exact_fit_has_no_extra_window():
    # 11 words, size 5, step 3: the third window ends exactly at the last word.
    chunks = chunk_words(words(11), size=5, overlap=2)
    assert chunks == ["w0 w1 w2 w3 w4", "w3 w4 w5 w6 w7", "w6 w7 w8 w9 w10"]


def test_no_overlap_tiles_the_text():
    assert chunk_words(words(10), size=5, overlap=0) == [words(5), "w5 w6 w7 w8 w9"]


def test_consecutive_windows_share_overlap_words():
    size, overlap = 7, 3
    chunks = chunk_words(words(40), size=size, overlap=overlap)
    for before, after in zip(chunks[:-2], chunks[1:-1], strict=True):
        assert before.split()[-overlap:] == after.split()[:overlap]


@pytest.mark.parametrize(
    ("n", "size", "overlap"), [(6, 5, 0), (13, 4, 1), (40, 16, 4), (101, 10, 9)]
)
def test_last_window_keeps_size_words_and_covers_every_word(n, size, overlap):
    text = words(n)
    chunks = chunk_words(text, size=size, overlap=overlap)
    assert len(chunks) > 1
    assert all(len(c.split()) == size for c in chunks)
    assert chunks[-1].split()[-1] == f"w{n - 1}"  # ends at the last word
    covered = {w for c in chunks for w in c.split()}
    assert covered == set(text.split())
    assert len(set(chunks)) == len(chunks)  # no duplicated windows


@pytest.mark.parametrize(
    ("size", "overlap"), [(0, 0), (-1, 0), (5, -1), (5, 5), (5, 6)]
)
def test_invalid_arguments_raise(size, overlap):
    with pytest.raises(ValueError):
        chunk_words("a b c", size=size, overlap=overlap)


# --- chunk_document ------------------------------------------------------------- #


def test_chunk_document_numbers_chunks_in_order():
    chunks = list(chunk_document("doc", "A title", words(12), size=5, overlap=2))
    assert [c.chunk_no for c in chunks] == [0, 1, 2, 3]
    assert all(isinstance(c, Chunk) for c in chunks)
    assert all(c.doc_id == "doc" and c.title == "A title" for c in chunks)
    assert [c.n_words for c in chunks] == [5, 5, 5, 5]
    assert chunks[0].text == "w0 w1 w2 w3 w4"


def test_chunk_document_normalises_title_and_text():
    (chunk,) = chunk_document(
        "d", " ﬁrst\x00 title ", "body\ttext\x07 here", size=10, overlap=0
    )
    assert chunk.title == "first title"
    assert chunk.text == "body text here"
    assert chunk.n_words == 3


@pytest.mark.parametrize("text", [None, "", "  \x00 "])
def test_title_only_document_is_one_chunk_of_its_title(text):
    chunks = list(chunk_document("d", "Only a title", text, size=5, overlap=1))
    assert chunks == [
        Chunk(
            doc_id="d", chunk_no=0, title="Only a title", text="Only a title", n_words=3
        )
    ]


@pytest.mark.parametrize(("title", "text"), [(None, None), ("", ""), (" ", "\x00")])
def test_empty_document_yields_nothing(title, text):
    assert list(chunk_document("d", title, text, size=5, overlap=1)) == []


def test_chunk_document_stringifies_doc_id():
    (chunk,) = chunk_document(42, "t", "x y", size=5, overlap=0)
    assert chunk.doc_id == "42"


# --- embedding_input ------------------------------------------------------------ #


def test_embedding_input_prefixes_the_title():
    assert embedding_input("Espresso", "Hot water.") == "Espresso. Hot water."


def test_embedding_input_without_title_is_the_text():
    assert embedding_input("", "Hot water.") == "Hot water."


def test_embedding_input_does_not_repeat_a_title_only_chunk():
    assert embedding_input("Only a title", "Only a title") == "Only a title"
