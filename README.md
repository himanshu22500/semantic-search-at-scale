# semantic-search-at-scale

Hybrid semantic search (dense vectors + BM25 keywords) over **millions of public
documents on a single 16 GB machine**: resumable GPU ingestion, on-disk indexes,
reciprocal rank fusion with an optional cross-encoder rerank, metadata filters,
incremental updates, and a hardened HTTP API with metrics and traces. Latency,
recall and relevance are all measured by reproducible benchmarks in this repo.

<!-- HEADLINE:START -->
**Measured at 1,000,000 MS MARCO passages on one Apple M5 with 16 GB RAM**, a
machine shared with other heavy jobs (each result file records its load average):

| | Result | Source |
|---|---|---|
| Scale | 1,000,000 passages → 1,000,002 chunks, embedded, BM25 + IVF_RQ indexed | `ingest-msmarco-1m.json` |
| ANN recall@10 vs exact brute force | **0.966** at p50 **6.0 ms** per ANN call (IVF_RQ, nprobes 80, refine 4; 500 queries) | `recall-msmarco-1m-index-types.json` |
| Hybrid search over HTTP | **58 QPS**, p50 **16.3 ms** at concurrency 1; **114 QPS** at concurrency 16 (p95 188 ms) | `load-msmarco-1m.json` |
| BM25 search over HTTP | **480 QPS** at concurrency 16 (p50 32.5 ms) | `load-msmarco-1m.json` |
| BEIR SciFact nDCG@10 | BM25 0.668 · vector 0.711 · **hybrid 0.719** | `relevance-scifact.json` |
| BEIR NFCorpus nDCG@10 | BM25 0.323 · vector 0.343 · **hybrid 0.364** | `relevance-nfcorpus.json` |
| Embedding throughput (GPU, fp16) | **824 passages/s** (msmarco-100k, quiet machine) | `ingest-msmarco-100k.json` |
| Optimisation: index default | recall@10 0.847 (IVF_PQ, nprobes 20) → **0.966** (IVF_RQ, nprobes 80) | `recall-msmarco-1m*.json` |
| Optimisation: rerank on GPU | hybrid + rerank p50 698 ms (CPU) → **156 ms** (GPU) at concurrency 1 | `load-msmarco-1m*.json` |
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

Split a corpus into shards by `doc_id` and search them all at once, from the
terminal or through a router that serves the same API
([`docs/operations.md`](docs/operations.md#sharded-search)):

```bash
uv run semsearch build msmarco-100k --shard 0/2   # collection msmarco-100k-shard-0-of-2
uv run semsearch build msmarco-100k --shard 1/2
uv run semsearch search --shards msmarco-100k-shard-0-of-2,msmarco-100k-shard-1-of-2 "vitamin d"
uv run semsearch serve --shards shards.toml       # local collections and remote `semsearch serve`s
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
| **Sharding** | One query fanned out to N shard collections, in-process or remote over HTTP, and merged into one ranking: each retriever's lists merged by score, then fused, reranked and paged as for one collection. Documents routed to shards by a jump hash of `doc_id`, for the split (`--shard i/N`) and for every upsert and delete. Per-shard timeouts, a minimum number of shards, partial results marked, per-shard status, timings, metrics and spans. |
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
<!-- generated from benchmarks/results/*.json: edit those, not this -->

### Ingestion

Embedding throughput is model time over the shards embedded in that collection; index build is LanceDB load + ANN training, and tantivy.

| Collection | Docs | Chunks | Model (device) | Chunks/s | Docs/s | Index build |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| msmarco-100k | 100,000 | 100,001 | bge-small-en-v1.5 (mps) | 824 | 824 | LanceDB IVF_RQ 2.7 s, BM25 0.8 s |
| msmarco-1m | 1,000,000 | 1,000,002 | bge-small-en-v1.5 (mps) | 455 | 455 | LanceDB IVF_RQ 43 s, BM25 7.5 s |

- `semsearch bench ingest msmarco-100k` · Apple M5, 16 GB RAM, macOS 27.2.1 · commit `ea4c391` · 2026-12-06
- `semsearch bench ingest msmarco-1m` · Apple M5, 16 GB RAM, macOS 27.2.1 · commit `ea4c391` · 2026-12-06

### Relevance

nDCG@10 / recall@100 on the collection's public qrels, ranking documents (best chunk per document); best nDCG@10 per row in bold.

| Collection | Queries | BM25 | Vector | Hybrid | Hybrid + rerank |
| --- | ---: | ---: | ---: | ---: | ---: |
| nfcorpus | 323 | 0.323 / 0.254 | 0.343 / 0.313 | **0.364 / 0.321** | 0.344 / 0.305 |
| scifact | 300 | 0.668 / 0.908 | 0.711 / 0.947 | **0.719 / 0.967** | 0.675 / 0.967 |

- `semsearch bench relevance nfcorpus` · Apple M5, 16 GB RAM, macOS 27.2.1 · load avg 63.84 (shared machine) · commit `3253e78` + uncommitted changes · 2026-12-06
- `semsearch bench relevance scifact` · Apple M5, 16 GB RAM, macOS 27.2.1 · load avg 158.83 (shared machine) · commit `3253e78` + uncommitted changes · 2026-12-06

### ANN recall

Recall@10 of the ANN index against exact brute-force search, and the latency of the vector search alone. Only the rows on the recall/latency frontier are shown; the JSON has the full sweep.

| Collection | Rows | Index | nprobes | refine | Recall@10 | p50 ms | p95 ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| msmarco-1m | 1,000,002 | IVF_HNSW_SQ | 20 | 1 | 0.865 | 5.91 | 10.8 |
| msmarco-1m | 1,000,002 | IVF_HNSW_SQ | 20 | 4 | 0.877 | 7.39 | 18.2 |
| msmarco-1m | 1,000,002 | IVF_HNSW_SQ | 40 | 4 | 0.933 | 8.34 | 14.5 |
| msmarco-1m | 1,000,002 | IVF_HNSW_SQ | 80 | 4 | 0.964 | 10.8 | 19.0 |
| msmarco-1m | 1,000,002 | IVF_SQ | 20 | 1 | 0.862 | 4.47 | 9.04 |
| msmarco-1m | 1,000,002 | IVF_SQ | 20 | 4 | 0.877 | 4.95 | 16.3 |
| msmarco-1m | 1,000,002 | IVF_SQ | 40 | 1 | 0.910 | 5.52 | 13.0 |
| msmarco-1m | 1,000,002 | IVF_SQ | 40 | 4 | 0.927 | 6.04 | 15.2 |
| msmarco-1m | 1,000,002 | IVF_SQ | 80 | 4 | 0.960 | 11.5 | 33.5 |
| msmarco-1m | 1,000,002 | IVF_RQ | 80 | 1 | 0.954 | 3.16 | 4.48 |
| msmarco-1m | 1,000,002 | IVF_RQ | 80 | 4 | 0.966 | 6.04 | 11.5 |
| msmarco-1m | 1,000,002 | none (exact scan) | — | — | 1.000 | 834.4 | 3490.5 |
| msmarco-1m | 1,000,002 | IVF_PQ | 10 | 1 | 0.613 | 13.9 | 57.3 |
| msmarco-1m | 1,000,002 | IVF_PQ | 20 | 10 | 0.870 | 14.0 | 54.2 |
| msmarco-1m | 1,000,002 | IVF_PQ | 40 | 4 | 0.886 | 14.9 | 67.6 |
| msmarco-1m | 1,000,002 | IVF_PQ | 80 | 4 | 0.908 | 15.2 | 65.6 |
| msmarco-1m | 1,000,002 | IVF_PQ | 40 | 10 | 0.914 | 15.4 | 65.2 |
| msmarco-1m | 1,000,002 | IVF_PQ | 80 | 10 | 0.939 | 16.1 | 58.4 |
| msmarco-1m | 1,000,002 | none (exact scan) | — | — | 1.000 | 1889.3 | 5035.9 |

- `semsearch bench recall msmarco-1m --queries 500 --nprobes 10,20,40,80 --refine 1,4 --index-types IVF_HNSW_SQ,IVF_SQ,IVF_RQ --label msmarco-1m-index-types` · Apple M5, 16 GB RAM, macOS 27.2.1 · load avg 56.87 (shared machine) · commit `3253e78` + uncommitted changes · 2026-12-06
- `semsearch bench recall msmarco-1m --queries 500 --nprobes 5,10,20,40,80 --refine 1,4,10` · Apple M5, 16 GB RAM, macOS 27.2.1 · load avg 169.35 (shared machine) · commit `3253e78` + uncommitted changes · 2026-12-06

### Latency and throughput

Closed-loop HTTP load on `GET /api/search` (k = 10): client-side latency, and successful queries per second.

| Run | Mode | Concurrency | QPS | p50 ms | p95 ms | p99 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| msmarco-1m | BM25 | 1 | 197.3 | 5.04 | 9.11 | 10.5 |
| msmarco-1m | BM25 | 16 | 479.9 | 32.5 | 44.0 | 52.7 |
| msmarco-1m | Vector | 1 | 74.7 | 12.9 | 17.7 | 21.9 |
| msmarco-1m | Vector | 16 | 144.7 | 108.1 | 148.5 | 180.4 |
| msmarco-1m | Hybrid | 1 | 58.1 | 16.3 | 23.1 | 29.8 |
| msmarco-1m | Hybrid | 16 | 113.9 | 135.6 | 188.4 | 244.8 |
| msmarco-1m | Hybrid + rerank | 1 | 1.5 | 697.8 | 967.3 | 981.5 |
| msmarco-1m | Hybrid + rerank | 16 | 2.1 | 6709.9 | 8731.4 | 8812.3 |
| msmarco-1m-before | Hybrid | 1 | 62.5 | 15.5 | 21.6 | 28.6 |
| msmarco-1m-before | Hybrid | 16 | 141.2 | 109.6 | 156.7 | 201.8 |
| msmarco-1m-rerank-gpu | Hybrid + rerank | 1 | 6.1 | 155.6 | 236.9 | 264.8 |
| msmarco-1m-rerank-gpu | Hybrid + rerank | 16 | 6.9 | 2351.7 | 2681.8 | 2708.0 |

- `semsearch bench load --url http://127.0.0.1:18731 --collection msmarco-1m --modes bm25,vector,hybrid,hybrid+rerank --concurrency 1,16 --duration 15 --label msmarco-1m` · Apple M5, 16 GB RAM, macOS 27.2.1 · load avg 12.97 (shared machine) · commit `3253e78` + uncommitted changes · 2026-12-06
- `semsearch bench load --url http://127.0.0.1:18731 --collection msmarco-1m --modes hybrid --concurrency 1,16 --duration 15 --label msmarco-1m-before` · Apple M5, 16 GB RAM, macOS 27.2.1 · load avg 21.32 (shared machine) · commit `3253e78` + uncommitted changes · 2026-12-06
- `semsearch bench load --url http://127.0.0.1:18731 --collection msmarco-1m --modes hybrid+rerank --concurrency 1,16 --duration 15 --label msmarco-1m-rerank-gpu` · Apple M5, 16 GB RAM, macOS 27.2.1 · load avg 12.68 (shared machine) · commit `ea4c391` · 2026-12-06

<!-- BENCHMARKS:END -->

**Reading the tables.**

- **Scale.** Every MS MARCO number is at `msmarco-1m` (1,000,000 passages). A
  2M run was started with `--reuse-from msmarco-1m` and stopped at about 1.1M
  embedded, to finish within the time budget. The relevance numbers are on the
  full BEIR SciFact (5,183 docs, 300 queries) and NFCorpus (3,633 docs,
  323 queries) test sets.
- **Load-test runs.**
  - `msmarco-1m-before`: the first defaults (IVF_PQ, nprobes 20, refine 4, 4
    ONNX threads per query).
  - `msmarco-1m`: the current defaults (IVF_RQ, nprobes 80, refine 4, 1 ONNX
    thread per query, cross-encoder on the CPU).
  - `msmarco-1m-rerank-gpu`: the current defaults with the cross-encoder on the
    GPU (`SEMSEARCH_RERANK_BACKEND=sentence-transformers`, now the `auto`
    default when the `gpu` extra is installed).
  - The current defaults trade some throughput at concurrency 16
    (141 → 114 QPS) for recall@10 0.847 → 0.966.
  - The load generator runs on the same machine as the server.
- **Shared machine.** The 1M embedding (455 chunks/s) ran while other jobs kept
  the load average between about 45 and 180. The 100k re-run (824 chunks/s) was
  on a quiet machine. The relevance and recall sweeps also ran under heavy load,
  which inflates their latencies but not their recall or nDCG.
- **Embedding backends** (`benchmarks/results/embed-backends-msmarco-1m.json`,
  `scripts/embed_backends.py`):
  - Throughput: sentence-transformers on MPS embeds 769 passages/s; the CPU
    backends manage 125 (PyTorch) and 18 (ONNX) passages/s.
  - Query latency: the ONNX CPU backend embeds a single query at p50 5.2 ms.
  - Agreement: its vectors match the GPU ones (min cosine 0.999997). That's why
    queries are embedded on the CPU.

**Scaling a benchmark up.** Every benchmark takes the scale as a parameter:

```bash
uv run semsearch download msmarco-2m && uv run semsearch ingest msmarco-2m --reuse-from msmarco-1m
uv run semsearch index msmarco-2m
uv run semsearch bench recall msmarco-2m --queries 1000 --nprobes 20,40,80,160 --refine 1,4,10 \
    --index-types IVF_RQ,IVF_HNSW_SQ
LABEL=msmarco-2m scripts/load_bench.sh msmarco-2m msmarco-2m "1,8,32,64" 30
uv run semsearch bench relevance fiqa          # more BEIR sets: nfcorpus, fiqa
uv run semsearch bench report                  # regenerate these tables
```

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
- **Shards merge before they fuse.** Each shard returns its BM25 and vector
  lists; the router merges each across shards by score, then fuses and
  reranks once, so a sharded search ranks like one collection.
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

See [`ROADMAP.md`](ROADMAP.md). Next: read replicas that follow the writer, a
learned sparse retriever (SPLADE) as a third signal, streaming ingestion, query
caching.

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Datasets are downloaded by `semsearch download`
and never committed. Each keeps its own licence: MS MARCO is for non-commercial
research use only. See [`docs/datasets.md`](docs/datasets.md).
