# Contributing

The full working agreement is in [`AGENTS.md`](AGENTS.md); decisions are logged
in [`docs/decisions.md`](docs/decisions.md). The short version follows.

## Flow

1. Take a GitHub Issue labelled **`ready`**; assign yourself and add
   **`in-progress`**.
2. Branch `feat/<issue#>-slug`. **One feature per PR.**
3. Write the code **and offline tests**. Run the quality gates below.
4. Open a PR: `Closes #N`, what you did, and what is verified offline versus
   what needs a real run (models, GPU, a full-size collection, the `claude`
   CLI). Label it `needs-local-verification` if it needs one.
5. CI gates the PR; the maintainer reviews and merges.

## Local setup

Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/himanshu22500/semantic-search-at-scale
cd semantic-search-at-scale

uv sync --extra gpu   # on a machine with a GPU (Apple MPS or CUDA): torch + sentence-transformers
uv sync               # anywhere else: CPU embedding through fastembed (ONNX)

cp .env.example .env  # optional: every value shown is the default
```

Add `--extra otel` to export traces over OTLP.

An end-to-end check on a small corpus (downloads the data and the models):

```bash
uv run semsearch build scifact
uv run semsearch search scifact "vitamin D and bone density"
uv run semsearch serve --collection scifact   # search UI on http://127.0.0.1:8000
```

## Quality gates

CI runs these; run them before you push:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest --cov=semsearch
```

CI also builds the Docker image and smoke-tests it (`--help`, non-root user,
imports). Run `docker build -t semsearch:local .` when you touch the
`Dockerfile`, the dependencies or anything the image imports.

## Tests

Every test is offline: no network, no model downloads, no secrets, no real
`claude` CLI. Patterns to reuse:

| Need | Use |
|---|---|
| A searchable collection | The `indexed` and `engine` fixtures (`tests/conftest.py`): a tiny corpus, chunked, embedded with `HashEmbedder` and indexed in `tmp_path`. |
| A sharded corpus | The `shard_collections` fixture: the tiny corpus split by `doc_id` into two shard collections, each built like `indexed`. Remote shards: `httpx.MockTransport`, or a `TestClient` of a shard's app (`tests/test_router.py`). |
| Spans | The `spans` fixture: an in-memory OpenTelemetry exporter. |
| An embedder | `HashEmbedder(64)`: feature hashing, no model, deterministic. |
| A reranker | `OverlapReranker`: word overlap, no model. |
| HTTP | `httpx.MockTransport`; `FakeHub` in `tests/test_datasets.py` serves files with range requests. |
| An LLM | `FakeProvider` (`semsearch.llm.provider`), with canned replies. |
| Settings | `monkeypatch.setenv("SEMSEARCH_...")`; the autouse fixture clears the settings cache around each test. |

## Conventions

- Match the surrounding code's style and comment density. Ruff (line length 88,
  target Python 3.11) and mypy are the arbiters.
- A new setting goes in `config.py` and `.env.example` together, with its
  default and a one-line comment.
- A new query stage runs inside `Stages.stage(name)`, so it gets a timing, a
  metric and a span.
- A change to the LanceDB columns or the tantivy schema bumps `SCHEMA_VERSION`
  and extends `semsearch reindex` to migrate.
- New commands, flags, settings, endpoints and metrics are documented in the
  same PR (`docs/operations.md`, `docs/architecture.md`, `docs/benchmarks.md`).
- Numbers in the README come only from `benchmarks/results/` via
  `semsearch bench report`. No hand-typed figures anywhere in the docs.
- Never commit data, indexes, model weights, `.env` or keys.
- LLM calls only through the provider interface; never Fable models.
- Record durable decisions in `docs/decisions.md` and direction in
  `ROADMAP.md`, never only in chat.
- The project is an open-source search service; describe it that way, and call
  the web page the "search UI".
