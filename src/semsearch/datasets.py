"""Public corpora: download, normalise into one layout, and note the licence.

Every collection is written to ``<data_dir>/collections/<name>/``:

- ``corpus.parquet``: ``doc_id``, ``title``, ``text``, ``source``
- ``queries.parquet``: ``query_id``, ``text`` (only queries that have qrels)
- ``qrels.tsv``: ``query_id``, ``doc_id``, ``score`` (graded relevance)
- ``dataset.json``: where it came from, its licence, and its size

Collections:

- ``scifact``, ``nfcorpus``, ``fiqa``: BEIR test sets, for relevance benchmarks.
- ``msmarco-<N>`` (e.g. ``msmarco-100k``, ``msmarco-1m``) and ``msmarco-full``:
  the first ``N`` (or all 8,841,823) passages of MS MARCO, for scale. Only the parquet
  row groups that hold those passages are downloaded, through HTTP range reads,
  and each is cached on disk so an interrupted download resumes. Dev queries are
  kept when every passage judged relevant for them is inside the subset.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HF = "https://huggingface.co/datasets"


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    hf_repo: str
    split: str
    licence: str
    homepage: str


BEIR = {
    "scifact": DatasetInfo(
        "scifact",
        "BeIR/scifact",
        "test",
        "CC BY-SA 4.0 (BEIR on Hugging Face); upstream SciFact is CC BY-NC 2.0",
        "https://github.com/allenai/scifact",
    ),
    "nfcorpus": DatasetInfo(
        "nfcorpus",
        "BeIR/nfcorpus",
        "test",
        "CC BY-SA 4.0 (BEIR on Hugging Face); upstream NFCorpus: research use",
        "https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/",
    ),
    "fiqa": DatasetInfo(
        "fiqa",
        "BeIR/fiqa",
        "test",
        "CC BY-SA 4.0 (BEIR on Hugging Face); upstream FiQA-2018: research use",
        "https://sites.google.com/view/fiqa/",
    ),
}
MSMARCO = DatasetInfo(
    "msmarco",
    "BeIR/msmarco",
    "dev",
    "CC BY-SA 4.0 (BEIR on Hugging Face); upstream MS MARCO terms: "
    "non-commercial research use only",
    "https://microsoft.github.io/msmarco/",
)

_MSMARCO_NAME = re.compile(r"^msmarco-(?:(\d+)([km]?)|(full))$")
MSMARCO_PASSAGES = 8_841_823


def known(name: str) -> bool:
    return name in BEIR or bool(_MSMARCO_NAME.match(name))


def msmarco_size(name: str) -> int | None:
    found = _MSMARCO_NAME.match(name)
    if not found:
        return None
    if found.group(3):
        return MSMARCO_PASSAGES
    number, unit = int(found.group(1)), found.group(2)
    return number * {"": 1, "k": 1_000, "m": 1_000_000}[unit]


def collection_dir(data_dir: Path, name: str) -> Path:
    return Path(data_dir) / "collections" / name


def hf_file(repo: str, path: str) -> str:
    return f"{HF}/{repo}/resolve/main/{path}"


# --- downloading ---------------------------------------------------------------- #


def download_file(client: httpx.Client, url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest``, resuming a partial ``.part`` file with an
    HTTP range request. A finished file is never downloaded again."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with client.stream("GET", url, headers=headers) as response:
        if response.status_code == 416:  # the part file is already complete
            part.rename(dest)
            return dest
        response.raise_for_status()
        mode = "ab" if have and response.status_code == 206 else "wb"
        with part.open(mode) as fh:
            for block in response.iter_bytes(1 << 20):
                fh.write(block)
    part.rename(dest)
    return dest


class RangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests, so pyarrow can read
    a remote parquet file's footer and single row groups without the rest."""

    def __init__(self, client: httpx.Client, url: str) -> None:
        self._client = client
        head = client.head(url)
        head.raise_for_status()
        self._url = str(head.url)
        self.size = int(head.headers["content-length"])
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        else:
            self._pos = self.size + offset
        return self._pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self._pos
        if n == 0 or self._pos >= self.size:
            return b""
        end = min(self.size, self._pos + n) - 1
        response = self._client.get(
            self._url, headers={"Range": f"bytes={self._pos}-{end}"}
        )
        response.raise_for_status()
        data = response.content
        self._pos += len(data)
        return data

    def readinto(self, buffer) -> int:  # type: ignore[override]
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def read_parquet_url(client: httpx.Client, url: str) -> pa.Table:
    response = client.get(url)
    response.raise_for_status()
    return pq.read_table(io.BytesIO(response.content))


def read_qrels(text: str) -> list[tuple[str, str, int]]:
    """BEIR qrels TSV: a ``query-id corpus-id score`` header, then rows."""
    rows = []
    for line in text.splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 3 or parts[0] in ("query-id", "query_id"):
            continue
        rows.append((parts[0], parts[1], int(float(parts[2]))))
    return rows


def write_qrels(path: Path, rows: list[tuple[str, str, int]]) -> None:
    with path.open("w") as fh:
        fh.write("query_id\tdoc_id\tscore\n")
        for query_id, doc_id, score in rows:
            fh.write(f"{query_id}\t{doc_id}\t{score}\n")


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    for query_id, doc_id, score in read_qrels(Path(path).read_text()):
        qrels.setdefault(query_id, {})[doc_id] = score
    return qrels


def _corpus_table(table: pa.Table, source: str) -> pa.Table:
    """BEIR's ``_id``/``title``/``text`` columns, as ``doc_id``/``title``/
    ``text``/``source`` strings."""
    n = table.num_rows
    title = (
        table.column("title").cast(pa.string())
        if "title" in table.column_names
        else pa.array([""] * n, pa.string())
    )
    return pa.table(
        {
            "doc_id": table.column("_id").cast(pa.string()),
            "title": pc.fill_null(title, ""),
            "text": pc.fill_null(table.column("text").cast(pa.string()), ""),
            "source": pa.array([source] * n, pa.string()),
        }
    )


def _queries_table(table: pa.Table, keep: set[str]) -> pa.Table:
    ids = table.column("_id").cast(pa.string()).to_pylist()
    texts = table.column("text").cast(pa.string()).to_pylist()
    rows = [(i, t) for i, t in zip(ids, texts, strict=True) if i in keep]
    return pa.table(
        {
            "query_id": pa.array([r[0] for r in rows], pa.string()),
            "text": pa.array([r[1] for r in rows], pa.string()),
        }
    )


def _write_info(out: Path, info: DatasetInfo, **extra) -> dict:
    meta = {**asdict(info), **extra}
    (out / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def download_beir(client: httpx.Client, name: str, data_dir: Path) -> dict:
    info = BEIR[name]
    out = collection_dir(data_dir, name)
    out.mkdir(parents=True, exist_ok=True)
    corpus = read_parquet_url(
        client, hf_file(info.hf_repo, "corpus/corpus-00000-of-00001.parquet")
    )
    pq.write_table(_corpus_table(corpus, name), out / "corpus.parquet")
    qrels_text = client.get(hf_file(f"{info.hf_repo}-qrels", f"{info.split}.tsv"))
    qrels_text.raise_for_status()
    qrels = read_qrels(qrels_text.text)
    write_qrels(out / "qrels.tsv", qrels)
    queries = read_parquet_url(
        client, hf_file(info.hf_repo, "queries/queries-00000-of-00001.parquet")
    )
    queries = _queries_table(queries, {q for q, _, _ in qrels})
    pq.write_table(queries, out / "queries.parquet")
    return _write_info(
        out,
        info,
        collection=name,
        n_docs=corpus.num_rows,
        n_queries=queries.num_rows,
        n_qrels=len(qrels),
    )


def msmarco_passages(
    client: httpx.Client, size: int, raw_dir: Path
) -> Iterator[pa.Table]:
    """The first ``size`` MS MARCO passages, one table per parquet row group.

    A full local copy at ``raw_dir/corpus.parquet`` is read directly. Otherwise
    each needed row group is range-read from Hugging Face and cached as
    ``raw_dir/rg-NNNNN.parquet``.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    full = raw_dir / "corpus.parquet"
    remote: pq.ParquetFile | None = None
    local = pq.ParquetFile(full) if full.exists() else None
    left = size
    group = 0
    while left > 0:
        if local is not None:
            if group >= local.metadata.num_row_groups:
                break
            table = local.read_row_group(group)
        else:
            cached = raw_dir / f"rg-{group:05d}.parquet"
            if not cached.exists():
                if remote is None:
                    remote = pq.ParquetFile(
                        RangeFile(
                            client,
                            hf_file(
                                MSMARCO.hf_repo, "corpus/corpus-00000-of-00001.parquet"
                            ),
                        )
                    )
                if group >= remote.metadata.num_row_groups:
                    break
                tmp = cached.with_name(cached.name + ".part")
                pq.write_table(remote.read_row_group(group), tmp)
                tmp.rename(cached)
            table = pq.read_table(cached)
        if table.num_rows > left:
            table = table.slice(0, left)
        left -= table.num_rows
        group += 1
        yield table


def download_msmarco(client: httpx.Client, name: str, data_dir: Path) -> dict:
    size = msmarco_size(name)
    if size is None:
        raise ValueError(f"not an msmarco-<N> collection: {name}")
    out = collection_dir(data_dir, name)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(data_dir) / "raw" / "msmarco"
    writer: pq.ParquetWriter | None = None
    doc_ids: set[str] = set()
    tmp = out / "corpus.parquet.part"
    try:
        for table in msmarco_passages(client, size, raw):
            part = _corpus_table(table, "msmarco")
            doc_ids.update(part.column("doc_id").to_pylist())
            if writer is None:
                writer = pq.ParquetWriter(tmp, part.schema)
            writer.write_table(part, row_group_size=65536)
    finally:
        if writer is not None:
            writer.close()
    tmp.rename(out / "corpus.parquet")

    qrels_response = client.get(
        hf_file(f"{MSMARCO.hf_repo}-qrels", f"{MSMARCO.split}.tsv")
    )
    qrels_response.raise_for_status()
    by_query: dict[str, list[tuple[str, str, int]]] = {}
    for row in read_qrels(qrels_response.text):
        by_query.setdefault(row[0], []).append(row)
    # Keep a dev query only if every passage judged for it is in the subset.
    kept = [
        row
        for rows in by_query.values()
        if all(doc in doc_ids for _, doc, _ in rows)
        for row in rows
    ]
    write_qrels(out / "qrels.tsv", kept)
    queries_path = Path(data_dir) / "raw" / "msmarco" / "queries.parquet"
    download_file(
        client,
        hf_file(MSMARCO.hf_repo, "queries/queries-00000-of-00001.parquet"),
        queries_path,
    )
    queries = _queries_table(pq.read_table(queries_path), {q for q, _, _ in kept})
    pq.write_table(queries, out / "queries.parquet")
    return _write_info(
        out,
        MSMARCO,
        collection=name,
        n_docs=len(doc_ids),
        n_queries=queries.num_rows,
        n_qrels=len(kept),
        note="first N passages; dev queries kept when all judged passages are in it",
    )


def download(name: str, data_dir: Path, client: httpx.Client | None = None) -> dict:
    """Download collection ``name`` (no-op for files already there)."""
    own = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=120)
    try:
        if name in BEIR:
            return download_beir(client, name, data_dir)
        if msmarco_size(name):
            return download_msmarco(client, name, data_dir)
        raise ValueError(
            f"unknown collection {name!r}: one of {sorted(BEIR)} or msmarco-<N>"
        )
    finally:
        if own:
            client.close()
