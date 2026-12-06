# semantic-search-at-scale

Hybrid semantic search (dense vectors + BM25 keywords) over **millions of public
documents on a single 16 GB machine**: resumable GPU ingestion, on-disk indexes,
reciprocal rank fusion with an optional cross-encoder rerank, metadata filters,
incremental updates, and a hardened HTTP API with metrics and traces. Latency,
recall and relevance are all measured by reproducible benchmarks in this repo.

<!-- HEADLINE:START -->
<!-- HEADLINE:END -->

Every number in this README comes from a JSON file in
[`benchmarks/results/`](benchmarks/results/), written by a `semsearch bench`
command. Each file records the command, dataset size, hardware, package
versions, git commit and the machine's load average. The tables below are
generated from those files (`semsearch bench report`). Method:
[`docs/benchmarks.md`](docs/benchmarks.md).

## Quickstart (100k passages)

```bash
uv sync --extra gpu                 # Apple Silicon / CUDA; `uv sync` for CPU only
uv run semsearch build msmarco-100k # download → chunk → embed → index (resumable)
uv run semsearch serve --collection msmarco-100k
# open http://127.0.0.1:8000 for the search UI, or:
curl 'http://127.0.0.1:8000/api/search?q=how+do+vaccines+work&mode=hybrid&k=5'
```

From the terminal:

```bash
uv run semsearch search msmarco-100k "symptoms of vitamin d deficiency" --mode hybrid
uv run semsearch search msmarco-100k "symptoms of vitamin d deficiency" --rerank --json
```

Scale up by changing the name: `msmarco-1m`, `msmarco-2m`, … `msmarco-full`
(8.8M passages). `--reuse-from` hard-links embedding shards that a smaller
collection already computed, since `msmarco-1m` is a prefix of the larger ones:

```bash
uv run semsearch download msmarco-2m
uv run semsearch ingest msmarco-2m --reuse-from msmarco-1m
uv run semsearch index msmarco-2m
```

With Docker (CPU image, non-root, no PyTorch):

```bash
docker compose --profile ingest run --rm indexer       # builds $SEMSEARCH_COLLECTION
docker compose up -d api                               # http://localhost:8000
docker compose --profile observability up -d           # + Prometheus and Jaeger
```

## What it does

| Area | What's there |
|---|---|
| **Ingestion** | Download (HTTP range reads of only the parquet row groups needed, cached and resumable), NFKC normalisation, 256-word chunks with overlap, batch embedding with `BAAI/bge-small-en-v1.5` on the GPU (MPS fp16) in checkpointed float16 shards. Killing the job loses at most one shard. Throughput is recorded per shard. |
| **Vector index** | LanceDB, embedded and on disk. IVF_RQ (RaBitQ binary codes) by default, with re-scoring against full vectors; IVF_PQ, IVF_SQ and IVF_HNSW_SQ are supported and benchmarked. Metadata prefilters, a scalar index on `doc_id`. |
| **Keyword index** | tantivy BM25 with English stemming. User text is never parsed as query syntax. |
| **Hybrid retrieval** | BM25 and ANN run in parallel, fused by reciprocal rank fusion (k = 60); optional cross-encoder rerank (`ms-marco-MiniLM-L-6-v2`); filters (`source`, `doc_id`, word-count range) pushed down into both indexes; pagination; document-level grouping. |
| **Updates** | Idempotent upserts (per-chunk content hashes; unchanged chunks keep their vectors), deletes, a versioned index schema, and `semsearch reindex` to migrate and rebuild. |
| **API** | FastAPI: API-key auth (admin keys for writes), a token-bucket rate limiter, CORS, body-size and parameter limits, timeouts with a bounded worker pool, `/healthz` and `/readyz`, graceful shutdown, JSON access logs with request ids. |
| **Observability** | Prometheus metrics (`/metrics`: per-stage and per-route latency histograms, request counts, rate-limit rejections), OpenTelemetry spans per stage (embed → ann → bm25 → fuse → rerank), exportable over OTLP. |
| **Benchmarks** | Ingestion throughput, BEIR nDCG@10 / recall@100 for BM25, vector, hybrid and hybrid + rerank, ANN recall@10 against exact brute force across an index-parameter sweep, and HTTP load tests at several concurrency levels. |
| **Optional LLM steps** | Query rewriting and LLM-as-judge labels through the headless Claude Code CLI behind a provider interface, locked down and capped at 100 calls per run. Search never needs an LLM. |
| **Quality gates** | CI runs ruff, mypy, pytest with coverage (all offline: hash embedder, mocked HTTP) and the Docker build. |

## Why search at millions of documents on one machine is hard

1. **Memory.** 1M × 384-d float32 vectors are 1.5 GB before any index
   structure, and the machine is shared. Here the vectors live on disk; RAM holds
   compressed codes (RaBitQ: about one bit per dimension), and only the top candidates are
   re-scored with full vectors read from disk.
2. **Recall vs latency.** An ANN index trades recall for speed through its knobs
   (partitions probed, re-score depth). The recall benchmark measures that
   trade-off against exact brute-force search instead of assuming it.
3. **Ingestion throughput.** Embedding is by far the slowest step. The pipeline
   batches on the GPU, writes checkpointed shards so a long job survives being
   killed, and never embeds the same shard twice.

Hybrid retrieval exists because neither signal wins alone: BM25 is strong on
exact terms (names, numbers, rare words) and dense vectors on paraphrase. RRF
fuses the two by rank, so no score calibration is needed.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion (offline, resumable)"]
        A[Public corpus<br/>HF parquet, range reads] --> B[Normalise + chunk]
        B --> S[(Chunk shards)]
        S --> C[Batch embed<br/>bge-small, GPU fp16]
        C --> D[(Checkpointed<br/>float16 embedding shards)]
    end
    subgraph Index["Indexes (on disk)"]
        D --> E[(LanceDB table + IVF_RQ<br/>system of record)]
        S --> F[(tantivy BM25)]
        U[Upserts / deletes] --> E
        U --> F
        E -. reindex .-> F
    end
    subgraph Query["Query path"]
        Q[Query] --> QE[Embed query<br/>ONNX on CPU]
        QE --> E
        Q --> F
        E --> R[RRF fusion<br/>filters pushed down]
        F --> R
        R --> X[Optional<br/>cross-encoder rerank]
        X --> API[FastAPI + search UI<br/>auth · limits · metrics · traces]
    end
```

More in [`docs/architecture.md`](docs/architecture.md).

## Benchmarks

<!-- BENCHMARKS:START -->
<!-- BENCHMARKS:END -->

## Design decisions

The full log with alternatives considered is in
[`docs/decisions.md`](docs/decisions.md). In short:

- **Embed once, index many times.** Embeddings are checkpointed shards; indexes
  are rebuilt from them with different settings without re-embedding.
- **GPU for bulk, CPU for queries.** Ingestion embeds on the GPU; the API embeds
  queries with ONNX on the CPU. Both produce the same vectors
  (`scripts/embed_backends.py`), so the CPU-only Docker image serves indexes
  built on a GPU host.
- **Embedded, on-disk indexes.** LanceDB and tantivy are libraries reading files.
  There is no database server to run, and memory stays small.
- **Fusion by rank.** RRF needs no per-corpus score calibration.
- **Filters inside the retrievers.** A selective filter still returns a full
  page.
- **The vector table is the system of record.** BM25 is derived from it, and the
  schema is versioned, so a reindex can always rebuild.
- **Measure, don't assume.** Recall is measured against exact search, relevance
  on public qrels, latency under concurrent load.

## Documentation

- [`docs/architecture.md`](docs/architecture.md): components, data flow, on-disk layout
- [`docs/operations.md`](docs/operations.md): deploy, configure, scale, reindex, troubleshoot
- [`docs/benchmarks.md`](docs/benchmarks.md): method and how to reproduce every table
- [`docs/extending.md`](docs/extending.md): new corpora, models, index backends
- [`docs/datasets.md`](docs/datasets.md): sources and licences
- [`docs/decisions.md`](docs/decisions.md): decision log

## Roadmap

See [`ROADMAP.md`](ROADMAP.md). Next: sharding and read replicas, a learned
sparse retriever (SPLADE) as a third signal, streaming ingestion, query caching.

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Datasets are downloaded by `semsearch download`
and never committed. Each keeps its own licence: MS MARCO is for non-commercial
research use only. See [`docs/datasets.md`](docs/datasets.md).
