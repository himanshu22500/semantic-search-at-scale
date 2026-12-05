"""Corpus downloads, served by an in-memory Hugging Face (httpx.MockTransport)."""

from __future__ import annotations

import io
import json
import re

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from semsearch.collection import Collection
from semsearch.datasets import (
    BEIR,
    MSMARCO,
    MSMARCO_PASSAGES,
    RangeFile,
    collection_dir,
    download,
    download_beir,
    download_file,
    download_msmarco,
    hf_file,
    known,
    load_qrels,
    msmarco_passages,
    msmarco_size,
    read_qrels,
    write_qrels,
)

_RANGE = re.compile(r"bytes=(\d+)-(\d*)")


class FakeHub:
    """Serves files by URL: HEAD gives the size, GET honours ``Range``."""

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files = dict(files or {})
        self.requests: list[httpx.Request] = []
        self.served: dict[str, int] = {}  # body bytes sent per URL

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        if url not in self.files:
            return httpx.Response(404)
        body = self.files[url]
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(body))})
        status, sent = 200, body
        if "range" in request.headers:
            found = _RANGE.fullmatch(request.headers["range"])
            assert found, request.headers["range"]
            start = int(found[1])
            end = int(found[2]) if found[2] else len(body) - 1
            if start >= len(body):
                return httpx.Response(416)
            status, sent = 206, body[start : end + 1]
        self.served[url] = self.served.get(url, 0) + len(sent)
        return httpx.Response(status, content=sent)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self), follow_redirects=True)

    def hits(self, url: str, method: str | None = None) -> list[httpx.Request]:
        return [
            r
            for r in self.requests
            if str(r.url) == url and (method is None or r.method == method)
        ]


def no_network(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"unexpected request: {request.method} {request.url}")


def parquet_bytes(table: pa.Table, **kwargs) -> bytes:
    buffer = io.BytesIO()
    pq.write_table(table, buffer, **kwargs)
    return buffer.getvalue()


def qrels_tsv(rows: list[tuple[str, str, int]]) -> bytes:
    lines = ["query-id\tcorpus-id\tscore"] + [f"{q}\t{d}\t{s}" for q, d, s in rows]
    return ("\n".join(lines) + "\n").encode()


# --- names ---------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("name", "size"),
    [
        ("msmarco-100k", 100_000),
        ("msmarco-1m", 1_000_000),
        ("msmarco-2m", 2_000_000),
        ("msmarco-500", 500),
        ("msmarco-full", MSMARCO_PASSAGES),
    ],
)
def test_msmarco_size(name, size):
    assert msmarco_size(name) == size
    assert known(name)


@pytest.mark.parametrize(
    "name",
    [
        "msmarco",
        "msmarco-",
        "msmarco-k",
        "msmarco-1g",
        "msmarco-1M",
        "msmarco-1.5m",
        "msmarco-100k-x",
        "msmarco-fullk",
        "scifact",
    ],
)
def test_msmarco_size_invalid(name):
    assert msmarco_size(name) is None


def test_known():
    assert all(known(name) for name in BEIR)
    assert not known("unknown")
    assert not known("msmarco-x")


def test_hf_file_url():
    assert hf_file("BeIR/scifact", "corpus/c.parquet") == (
        "https://huggingface.co/datasets/BeIR/scifact/resolve/main/corpus/c.parquet"
    )


def test_collection_dir(tmp_path):
    assert collection_dir(tmp_path, "x") == tmp_path / "collections" / "x"


# --- qrels ---------------------------------------------------------------------- #


def test_read_qrels_skips_headers_and_short_lines():
    text = (
        "query-id\tcorpus-id\tscore\n"
        "q1\td1\t1\n"
        "\n"
        "broken line\n"
        "query_id\tdoc_id\tscore\n"
        "q2\td2\t2.0\n"
        "  q3\td3\t0  \n"
    )
    assert read_qrels(text) == [("q1", "d1", 1), ("q2", "d2", 2), ("q3", "d3", 0)]


def test_qrels_round_trip(tmp_path):
    rows = [("q1", "d1", 1), ("q1", "d2", 2), ("q2", "d1", 0)]
    write_qrels(tmp_path / "qrels.tsv", rows)
    assert (tmp_path / "qrels.tsv").read_text().splitlines()[0] == (
        "query_id\tdoc_id\tscore"
    )
    assert load_qrels(tmp_path / "qrels.tsv") == {
        "q1": {"d1": 1, "d2": 2},
        "q2": {"d1": 0},
    }


# --- BEIR ----------------------------------------------------------------------- #


def beir_hub(name: str, corpus: pa.Table, queries: pa.Table, qrels: bytes) -> FakeHub:
    repo = BEIR[name].hf_repo
    return FakeHub(
        {
            hf_file(repo, "corpus/corpus-00000-of-00001.parquet"): parquet_bytes(
                corpus
            ),
            hf_file(repo, "queries/queries-00000-of-00001.parquet"): parquet_bytes(
                queries
            ),
            hf_file(f"{repo}-qrels", "test.tsv"): qrels,
        }
    )


def test_download_beir_writes_the_collection_layout(tmp_path):
    corpus = pa.table(
        {
            "_id": ["1", "2", "3"],
            "title": ["Alpha", None, "Gamma"],
            "text": ["first doc", "second doc", None],
        }
    )
    queries = pa.table({"_id": ["q1", "q2", "q3"], "text": ["one", "two", "three"]})
    qrels = qrels_tsv([("q1", "1", 1), ("q2", "3", 2), ("q2", "2", 1)])
    hub = beir_hub("scifact", corpus, queries, qrels)

    with hub.client() as client:
        meta = download("scifact", tmp_path, client)

    out = collection_dir(tmp_path, "scifact")
    assert sorted(p.name for p in out.iterdir()) == [
        "corpus.parquet",
        "dataset.json",
        "qrels.tsv",
        "queries.parquet",
    ]
    assert pq.read_table(out / "corpus.parquet").to_pydict() == {
        "doc_id": ["1", "2", "3"],
        "title": ["Alpha", "", "Gamma"],  # nulls become empty strings
        "text": ["first doc", "second doc", ""],
        "source": ["scifact"] * 3,
    }
    # q3 has no judgments, so it is not kept
    assert pq.read_table(out / "queries.parquet").to_pydict() == {
        "query_id": ["q1", "q2"],
        "text": ["one", "two"],
    }
    assert load_qrels(out / "qrels.tsv") == {"q1": {"1": 1}, "q2": {"3": 2, "2": 1}}

    on_disk = json.loads((out / "dataset.json").read_text())
    assert on_disk == meta
    assert meta["name"] == "scifact"
    assert meta["hf_repo"] == "BeIR/scifact"
    assert meta["split"] == "test"
    assert meta["licence"] == BEIR["scifact"].licence
    assert (meta["collection"], meta["n_docs"], meta["n_queries"], meta["n_qrels"]) == (
        "scifact",
        3,
        2,
        3,
    )
    assert {str(r.url) for r in hub.requests} == set(hub.files)

    # the layout is what Collection expects
    collection = Collection.open(tmp_path, "scifact")
    assert collection.corpus.exists() and collection.queries.exists()
    assert collection.qrels.exists() and collection.dataset_json.exists()


def test_download_beir_casts_ids_and_fills_a_missing_title(tmp_path):
    corpus = pa.table({"_id": [10, 20], "text": ["a", "b"]})  # no title column
    queries = pa.table({"_id": [1, 2], "text": ["x", "y"]})
    hub = beir_hub("nfcorpus", corpus, queries, qrels_tsv([("2", "20", 1)]))
    with hub.client() as client:
        meta = download_beir(client, "nfcorpus", tmp_path)
    out = collection_dir(tmp_path, "nfcorpus")
    corpus_out = pq.read_table(out / "corpus.parquet")
    assert corpus_out.schema.field("doc_id").type == pa.string()
    assert corpus_out.column("doc_id").to_pylist() == ["10", "20"]
    assert corpus_out.column("title").to_pylist() == ["", ""]
    assert pq.read_table(out / "queries.parquet").to_pydict() == {
        "query_id": ["2"],
        "text": ["y"],
    }
    assert meta["n_queries"] == 1


def test_download_beir_raises_on_http_errors(tmp_path):
    hub = FakeHub()  # every file is a 404
    with hub.client() as client, pytest.raises(httpx.HTTPStatusError):
        download("fiqa", tmp_path, client)


def test_download_rejects_unknown_collections(tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(no_network))
    with client, pytest.raises(ValueError, match="unknown collection"):
        download("not-a-corpus", tmp_path, client)
    with pytest.raises(ValueError):
        download_msmarco(client, "scifact", tmp_path)


# --- download_file -------------------------------------------------------------- #

URL = "https://example.test/file.bin"


def test_download_file_fresh(tmp_path):
    hub = FakeHub({URL: b"hello world"})
    dest = tmp_path / "sub" / "file.bin"
    with hub.client() as client:
        assert download_file(client, URL, dest) == dest
    assert dest.read_bytes() == b"hello world"
    assert not dest.with_name("file.bin.part").exists()
    assert "range" not in hub.requests[0].headers


def test_download_file_resumes_a_partial_file(tmp_path):
    hub = FakeHub({URL: b"hello world"})
    dest = tmp_path / "file.bin"
    (tmp_path / "file.bin.part").write_bytes(b"hello ")
    with hub.client() as client:
        download_file(client, URL, dest)
    assert hub.requests[0].headers["range"] == "bytes=6-"
    assert hub.served[URL] == len(b"world")  # only the missing tail
    assert dest.read_bytes() == b"hello world"
    assert not (tmp_path / "file.bin.part").exists()


def test_download_file_restarts_when_the_server_ignores_range(tmp_path):
    def full_only(request):
        return httpx.Response(200, content=b"fresh copy")

    dest = tmp_path / "file.bin"
    (tmp_path / "file.bin.part").write_bytes(b"stale")
    with httpx.Client(transport=httpx.MockTransport(full_only)) as client:
        download_file(client, URL, dest)
    assert dest.read_bytes() == b"fresh copy"  # overwritten, not appended


def test_download_file_416_means_the_part_is_complete(tmp_path):
    hub = FakeHub({URL: b"hello world"})
    dest = tmp_path / "file.bin"
    (tmp_path / "file.bin.part").write_bytes(b"hello world")
    with hub.client() as client:
        download_file(client, URL, dest)
    assert hub.requests[0].headers["range"] == "bytes=11-"
    assert dest.read_bytes() == b"hello world"


def test_download_file_never_refetches_a_finished_file(tmp_path):
    dest = tmp_path / "file.bin"
    dest.write_bytes(b"done")
    with httpx.Client(transport=httpx.MockTransport(no_network)) as client:
        assert download_file(client, URL, dest) == dest
    assert dest.read_bytes() == b"done"


def test_download_file_raises_on_errors(tmp_path):
    hub = FakeHub()
    dest = tmp_path / "file.bin"
    with hub.client() as client, pytest.raises(httpx.HTTPStatusError):
        download_file(client, URL, dest)
    assert not dest.exists()


# --- RangeFile ------------------------------------------------------------------ #


def test_range_file_reads_exact_byte_ranges():
    data = bytes(range(256)) * 4
    hub = FakeHub({URL: data})
    with hub.client() as client:
        remote = RangeFile(client, URL)
        assert remote.size == len(data)
        assert remote.readable() and remote.seekable()
        assert remote.read(10) == data[:10]
        assert hub.requests[-1].headers["range"] == "bytes=0-9"
        assert remote.tell() == 10
        assert remote.seek(100) == 100
        assert remote.read(5) == data[100:105]
        assert hub.requests[-1].headers["range"] == "bytes=100-104"
        assert remote.seek(-4, io.SEEK_END) == len(data) - 4
        assert remote.read(100) == data[-4:]  # clipped at the end
        assert remote.read(1) == b""  # at EOF: no request
        remote.seek(10)
        assert remote.seek(5, io.SEEK_CUR) == 15
        buffer = bytearray(3)
        assert remote.readinto(buffer) == 3
        assert bytes(buffer) == data[15:18]
        remote.seek(1000)
        assert remote.read() == data[1000:]  # read() reads to the end
        assert remote.read(0) == b""
    assert [r.method for r in hub.requests].count("HEAD") == 1


# --- MS MARCO ------------------------------------------------------------------- #

N_PASSAGES = 40
ROWS_PER_GROUP = 4  # -> 10 row groups
MSMARCO_CORPUS = hf_file(MSMARCO.hf_repo, "corpus/corpus-00000-of-00001.parquet")
MSMARCO_QUERIES = hf_file(MSMARCO.hf_repo, "queries/queries-00000-of-00001.parquet")
MSMARCO_QRELS = hf_file(f"{MSMARCO.hf_repo}-qrels", "dev.tsv")


def msmarco_corpus() -> pa.Table:
    rng = np.random.default_rng(0)
    # incompressible text, so the file is big enough that skipping row groups
    # visibly saves bytes
    return pa.table(
        {
            "_id": [str(i) for i in range(N_PASSAGES)],
            "title": [""] * N_PASSAGES,
            "text": [
                f"passage {i} " + rng.bytes(3000).hex() for i in range(N_PASSAGES)
            ],
        }
    )


@pytest.fixture
def marco_hub() -> FakeHub:
    corpus = parquet_bytes(msmarco_corpus(), row_group_size=ROWS_PER_GROUP)
    assert pq.ParquetFile(io.BytesIO(corpus)).metadata.num_row_groups == 10
    qrels = qrels_tsv(
        [
            ("q1", "0", 1),  # inside the first 6 passages
            ("q2", "1", 1),
            ("q2", "30", 1),  # q2 has a judged passage outside: dropped
            ("q3", "5", 1),  # inside, in the second row group
            ("q4", "39", 1),  # outside
        ]
    )
    queries = pa.table(
        {"_id": ["q1", "q2", "q3", "q4", "q5"], "text": ["a", "b", "c", "d", "e"]}
    )
    return FakeHub(
        {
            MSMARCO_CORPUS: corpus,
            MSMARCO_QRELS: qrels,
            MSMARCO_QUERIES: parquet_bytes(queries),
        }
    )


def test_download_msmarco_takes_the_first_n_passages(tmp_path, marco_hub):
    with marco_hub.client() as client:
        meta = download("msmarco-6", tmp_path, client)

    out = collection_dir(tmp_path, "msmarco-6")
    corpus = pq.read_table(out / "corpus.parquet")
    assert corpus.column("doc_id").to_pylist() == [str(i) for i in range(6)]
    assert set(corpus.column("source").to_pylist()) == {"msmarco"}
    assert corpus.column("text").to_pylist()[5].startswith("passage 5 ")

    # only the two row groups that hold passages 0-5 are fetched and cached,
    # each in full
    raw = tmp_path / "raw" / "msmarco"
    assert sorted(p.name for p in raw.glob("rg-*")) == [
        "rg-00000.parquet",
        "rg-00001.parquet",
    ]
    assert pq.read_table(raw / "rg-00001.parquet").num_rows == ROWS_PER_GROUP

    # dev queries are kept only when every judged passage is in the subset
    assert load_qrels(out / "qrels.tsv") == {"q1": {"0": 1}, "q3": {"5": 1}}
    assert pq.read_table(out / "queries.parquet").to_pydict() == {
        "query_id": ["q1", "q3"],
        "text": ["a", "c"],
    }
    assert (raw / "queries.parquet").exists()
    assert (meta["n_docs"], meta["n_queries"], meta["n_qrels"]) == (6, 2, 2)
    assert meta["collection"] == "msmarco-6"
    assert meta["name"] == "msmarco" and meta["split"] == "dev"
    assert json.loads((out / "dataset.json").read_text()) == meta
    assert not (out / "corpus.parquet.part").exists()


def test_download_msmarco_uses_http_range_reads(tmp_path, marco_hub):
    with marco_hub.client() as client:
        download_msmarco(client, "msmarco-6", tmp_path)
    assert len(marco_hub.hits(MSMARCO_CORPUS, "HEAD")) == 1
    gets = marco_hub.hits(MSMARCO_CORPUS, "GET")
    assert gets and all(_RANGE.fullmatch(r.headers["range"]) for r in gets)
    size = len(marco_hub.files[MSMARCO_CORPUS])
    assert marco_hub.served[MSMARCO_CORPUS] < size / 2  # 2 of 10 row groups


def test_download_msmarco_reuses_cached_row_groups(tmp_path, marco_hub):
    with marco_hub.client() as client:
        download_msmarco(client, "msmarco-6", tmp_path)
        before = len(marco_hub.hits(MSMARCO_CORPUS))
        # a smaller subset is served from the cache entirely
        meta = download_msmarco(client, "msmarco-3", tmp_path)
    assert len(marco_hub.hits(MSMARCO_CORPUS)) == before
    assert meta["n_docs"] == 3
    assert load_qrels(collection_dir(tmp_path, "msmarco-3") / "qrels.tsv") == {
        "q1": {"0": 1}
    }
    # the queries file was downloaded once
    assert len(marco_hub.hits(MSMARCO_QUERIES)) == 1


def test_download_msmarco_resumes_after_an_interruption(tmp_path, marco_hub):
    with marco_hub.client() as client:
        download_msmarco(client, "msmarco-6", tmp_path)
    raw = tmp_path / "raw" / "msmarco"
    first = raw / "rg-00000.parquet"
    stamp = first.stat().st_mtime_ns
    (raw / "rg-00001.parquet").unlink()  # as if killed mid-download
    (raw / "rg-00001.parquet.part").write_bytes(b"half a row group")
    marco_hub.requests.clear()

    with marco_hub.client() as client:
        meta = download_msmarco(client, "msmarco-6", tmp_path)
    assert meta["n_docs"] == 6
    assert first.stat().st_mtime_ns == stamp  # not fetched again
    assert pq.read_table(raw / "rg-00001.parquet").num_rows == ROWS_PER_GROUP
    assert marco_hub.hits(MSMARCO_CORPUS, "GET")  # only the missing group


def test_msmarco_passages_stops_at_the_end_of_the_file(tmp_path, marco_hub):
    with marco_hub.client() as client:
        tables = list(msmarco_passages(client, 10_000, tmp_path / "raw"))
    assert len(tables) == 10
    assert sum(t.num_rows for t in tables) == N_PASSAGES
    assert len(list((tmp_path / "raw").glob("rg-*.parquet"))) == 10


def test_msmarco_passages_reads_a_full_local_copy(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pq.write_table(msmarco_corpus(), raw / "corpus.parquet", row_group_size=4)
    with httpx.Client(transport=httpx.MockTransport(no_network)) as client:
        tables = list(msmarco_passages(client, 10, raw))
        everything = list(msmarco_passages(client, 10_000, raw))
    assert [t.num_rows for t in tables] == [4, 4, 2]
    ids = [i for t in tables for i in t.column("_id").to_pylist()]
    assert ids == [str(i) for i in range(10)]
    assert sum(t.num_rows for t in everything) == N_PASSAGES
    assert not list(raw.glob("rg-*"))  # nothing cached from the network
