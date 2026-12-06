# Extending

How to add a corpus, an embedding model, an index backend, a reranker or an LLM
provider. Each extension point is a small interface. Every addition needs
offline tests (no network, models or secrets); see
[`CONTRIBUTING.md`](../CONTRIBUTING.md) for the test fixtures.

## Adding a corpus

### The download layout

`semsearch download <name>` must leave four files in
`<data_dir>/collections/<name>/` (`datasets.collection_dir`):

| File | Columns | Notes |
|---|---|---|
| `corpus.parquet` | `doc_id`, `title`, `text`, `source` (all strings) | `title` may be empty; nulls become `""`. `source` is what the `source` filter matches. |
| `queries.parquet` | `query_id`, `text` | Only queries that have qrels. |
| `qrels.tsv` | `query_id`, `doc_id`, `score` | Tab-separated with that header; graded relevance as integers. |
| `dataset.json` | | Written by `_write_info`: the `DatasetInfo` fields (`name`, `hf_repo`, `split`, `licence`, `homepage`) plus `collection`, `n_docs`, `n_queries`, `n_qrels` and an optional `note`. |

`download` returns the `dataset.json` dict; the CLI prints `n_docs`, `n_queries`
and `licence` from it. Everything after this step (ingest, index, the
benchmarks) reads only these files.

A corpus without queries and qrels can still be searched, but the relevance and
load benchmarks need queries, and the relevance benchmark needs qrels. The
recall benchmark tops up missing queries with pseudo-queries drawn from the
chunks.

### A BEIR dataset on Hugging Face

If the dataset is published under `BeIR/<name>` with the usual BEIR files
(`corpus/corpus-00000-of-00001.parquet` and
`queries/queries-00000-of-00001.parquet` in `BeIR/<name>`, qrels in
`BeIR/<name>-qrels/<split>.tsv`), add one entry to `BEIR` in `datasets.py`:

```python
BEIR = {
    ...
    "trec-covid": DatasetInfo(
        "trec-covid",
        "BeIR/trec-covid",
        "test",
        "<licence of the Hugging Face copy>; upstream: <upstream terms>",
        "<upstream homepage>",
    ),
}
```

`download_beir` handles the rest. Record the licence as it is published,
including upstream terms that restrict use, and add the dataset to
[`datasets.md`](datasets.md).

### Any other source: register a loader

Write a loader with the same shape as `download_beir` and `download_msmarco`:

```python
def download_mycorpus(client: httpx.Client, name: str, data_dir: Path) -> dict:
    out = collection_dir(data_dir, name)
    out.mkdir(parents=True, exist_ok=True)
    # fetch with `client`, then write corpus.parquet, queries.parquet, qrels.tsv
    # (use _corpus_table, _queries_table and write_qrels where they fit)
    return _write_info(
        out, MYCORPUS_INFO, collection=name, n_docs=..., n_queries=..., n_qrels=...
    )
```

Then register it in two places in `datasets.py`:

- `download()`: dispatch the new name to the loader (it raises `unknown
  collection` for names it doesn't know);
- `known()`: accept the new name.

Guidelines:

- Take the `httpx.Client` you are given. Tests pass one built on
  `httpx.MockTransport` (see `FakeHub` in `tests/test_datasets.py`), so the
  loader runs offline.
- Make large downloads resumable: `download_file` resumes a `.part` file with a
  range request, and `RangeFile` lets pyarrow read single row groups of a remote
  parquet file.
- Write the corpus to a temporary name and rename it at the end, so a killed
  download never leaves a corpus that looks complete (`build` skips the
  download when `corpus.parquet` exists).
- Never commit the data. It lives under `data/`, which is gitignored.

## Adding an embedding model

### The `Embedder` protocol

```python
class Embedder(Protocol):
    name: str  # recorded in embeddings.json and vector.json; queries must match it
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_queries(self, texts: Sequence[str]) -> np.ndarray: ...
```

Both methods return a float32 array of shape `(len(texts), dim)` with
L2-normalised rows, so cosine similarity is a dot product. An empty input
returns shape `(0, dim)`.

### Prefixes

Some models are trained with instructions on one side. `query_prefix` and
`passage_prefix` in `embed.py` choose them from the model name:

| Model name contains | Query prefix | Passage prefix |
|---|---|---|
| `bge` and `-en` | `Represent this sentence for searching relevant passages: ` | none |
| `e5` | `query: ` | `passage: ` |
| anything else | none | none |

Add a rule there for a model family that needs one. Both GPU and CPU backends
use these functions, so the two sides stay consistent.

### Backends

| Backend | Class | Runs on | Used for |
|---|---|---|---|
| `sentence-transformers` | `SentenceTransformerEmbedder` | PyTorch on MPS or CUDA in fp16, or CPU (`gpu` extra) | Bulk ingestion (`auto` picks it when the extra is installed). |
| `fastembed` | `FastEmbedEmbedder` | ONNX Runtime on the CPU | Query embedding (`SEMSEARCH_QUERY_EMBED_BACKEND`), ingestion without the extra, the Docker image. |
| `hash` | `HashEmbedder` | numpy | Offline tests. Model names `hash-<dim>` select it. |

A new model works with the existing backends if both support it. fastembed
supports a fixed list of models; if the model is not on it, queries need
`SEMSEARCH_QUERY_EMBED_BACKEND=sentence-transformers`, which the CPU-only image
does not have.

A new backend goes into `load_embedder` (dispatch by backend name) and into the
allowed set of the `_backend` validator in `config.py`, which checks both
`SEMSEARCH_EMBED_BACKEND` and `SEMSEARCH_QUERY_EMBED_BACKEND`. Then add it to
`.env.example`.

### Re-embedding a collection

A collection embedded with one model refuses to continue with another. To
switch:

```bash
SEMSEARCH_EMBED_MODEL=<hf-model-id> uv run semsearch ingest <name> --force
uv run semsearch index <name>
```

`--force` re-chunks and re-embeds from scratch. `semsearch index` then rebuilds
both indexes; it drops any upserts made since the last build. At query time
`open_engine` reads the model name from `embeddings.json`, so `serve`, `search`
and the benchmarks embed queries with the model the corpus was built with.
`--reuse-from` reuses shards only from collections embedded with the same model.

Check that the GPU and CPU backends agree for the new model before relying on
the split:

```bash
uv run python scripts/embed_backends.py <name>
```

## Adding an index backend

`SearchEngine` (`search.py`) uses two retriever objects, `self.bm25` and
`self.vector`. A replacement or an additional retriever follows the same shape.

### What a retriever looks like

```python
class BM25Index:
    def __init__(
        self, collection: Collection
    ) -> None: ...  # opens the index, checks schema_version
    def refresh(self) -> None: ...  # see writes made since opening
    def count(self) -> int: ...
    def search(
        self, query: str, k: int = 10, *, filters: Filters | None = None
    ) -> list[Hit]: ...


class VectorIndex:
    def __init__(self, collection: Collection) -> None: ...
    def refresh(self) -> None: ...
    def count(self) -> int: ...
    def search(
        self,
        vector: np.ndarray,
        k: int = 10,
        *,
        filters: Filters | None = None,
        nprobes: int = 20,
        refine_factor: int | None = 4,
        exact: bool = False,
        columns: Sequence[str] = FIELDS,
    ) -> list[Hit]: ...
```

`search` returns at most `k` `Hit`s (`hits.py`), best first:

- `chunk_id`, `doc_id`, `chunk_no`, `title`, `text`, `source`, `n_words`
  filled from the index;
- `score`: the retriever's own score, higher is better (cosine similarity for
  vectors, BM25 for keywords);
- `ranks = {"<retriever>": rank}` (1-based) and
  `scores = {"<retriever>": score}`. Fusion and the search UI read these.

Requirements:

- **The same `chunk_id`s.** RRF fuses by `chunk_id`, so every retriever must
  index the same chunks with the same ids (the global row number from
  ingestion, or the id assigned by an upsert).
- **Filters inside the retriever.** Apply `Filters` (`source`, `doc_id`,
  `min_words`, `max_words`) as part of the index query, the way `to_sql` and
  `to_tantivy` in `filters.py` do. Filtering after retrieval returns short
  pages.
- **Schema version.** The build writes a manifest with
  `schema_version: SCHEMA_VERSION`, and the constructor calls `check_schema`.
- **Blocking calls are fine.** Searches run on worker threads.

### Where to wire it in

| Place | What to change |
|---|---|
| `SearchEngine.__init__` / `search` | Construct the retriever; call it in its mode; add its list to the `rrf({...})` call. `rrf` takes any number of named lists and optional per-list `weights`. |
| `cli.py` `index` | Build it (and write its manifest). |
| `updates.py` | Apply upserts and deletes to it, and rebuild it in `reindex` from the LanceDB table (the system of record). |
| `api.py` | `_record_index_rows` and `_indexes_open` read `engine.bm25.searcher` and `engine.vector.table` directly today; move them to `count()` for a backend without those attributes. |
| `bench/recall.py` | Uses LanceDB directly (`create_ann_index`, `list_indices`) for the index-type sweep. |
| `observability.py` | Run the new stage inside `stages.stage("<name>")` so it gets timings, a metric label and a span. |

## Adding a reranker

### The `Reranker` protocol

```python
class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...
```

`score` returns one float per text, in input order, higher meaning more
relevant. The scale doesn't matter: the scores only re-sort the head of the
fused list. `SearchEngine` calls it once per search with the top
`rerank_depth` fused chunks, sets each hit's `score` to the rerank score, adds
`ranks["rerank"]` and `scores["rerank"]`, and returns only those chunks, in
rerank order.

Existing implementations: `CrossEncoderReranker` (sentence-transformers, GPU),
`FastEmbedReranker` (ONNX on the CPU; maps
`cross-encoder/ms-marco-MiniLM-L-6-v2` to its fastembed name) and
`OverlapReranker` (word overlap, no model, for tests).

Register a new one in `load_reranker` under a backend name, then select it with
`SEMSEARCH_RERANK_BACKEND` and `SEMSEARCH_RERANK_MODEL`. The reranker is loaded
at start-up by `semsearch serve` (unless `--no-rerank`), and its latency shows
in the `rerank` stage.

## Adding an LLM provider

Search never needs an LLM. The optional steps (query rewriting with
`semsearch search --rewrite`, `semsearch bench judge`) call a provider.

### The `LLMProvider` protocol

```python
class LLMProvider(Protocol):
    name: str  # part of every cache key

    def complete(
        self, prompt: str, *, system: str, json_schema: dict | None = None
    ) -> LLMResult: ...


@dataclass(frozen=True)
class LLMResult:
    text: str
    structured: dict | None  # the parsed JSON when json_schema was given
    cost_usd: float
```

Rules for a provider:

- **Raise `LLMError`** on any failure (timeout, bad output, missing structured
  output when a schema was given). Callers degrade on it: query rewriting falls
  back to the original query.
- **Lock it down.** Prompts carry untrusted corpus text. The existing
  `ClaudeCodeProvider` runs `claude -p` with no tools, no MCP servers, no hooks
  and no session persistence, from an empty temporary directory, with the
  prompt on stdin. A new provider gives the model no tools and no access to the
  machine.
- **Budget and cache.** `get_provider` wraps the provider in `Budgeted`, which
  refuses the call past `SEMSEARCH_LLM_MAX_CALLS` (default 100) per run. Answers
  go through `llm/cache.py`, keyed by the provider's `name`, the task with its
  prompt version, and the input.
- **Never Fable models.** `refuse_fable` in the provider and the `llm_model`
  validator in `config.py` reject any model name containing "fable". Keep both
  checks for a new provider.
- **Register it in `get_provider`.** `SEMSEARCH_LLM_MODEL` is
  `<provider prefix>:<model>`; today only `claude-code:` exists (default
  `claude-code:claude-opus-5-5`). Add a prefix branch for the new provider.
- **Test with `FakeProvider`.** It answers from a list or a callable and
  records every call. The test suite points `SEMSEARCH_CLAUDE_BIN` at a missing
  path, so a forgotten fake fails instead of calling a real model.
