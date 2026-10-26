# semantic-search-at-scale

Hybrid semantic search (dense vectors + BM25 keywords) over **millions of public
documents on a single laptop**, with reproducible latency and relevance
benchmarks.

> **Status: work in progress.** This README is written first and updated as features
> land. Every number in it comes from a script in this repo, with the command,
> dataset size and hardware next to it. Anything not yet measured is marked
> **target**.

## What it is

- **Ingestion pipeline**: downloads a public corpus, normalises and chunks it, and
  embeds it in batches with a small model (`BAAI/bge-small-en-v1.5`, 384-d). Every
  batch is checkpointed, so a 1M-document job can be killed and resumed, and it
  reports throughput (docs/sec).
- **Vector index**: an embedded, on-disk ANN index with quantization. No Docker, no
  server process, and it fits in the RAM of a shared 16 GB machine.
- **Keyword index**: BM25 over the same chunks.
- **Hybrid retrieval**: reciprocal rank fusion (RRF) of the two result lists, an
  optional cross-encoder rerank stage, and metadata filters pushed down into both
  indexes.
- **Search API**: FastAPI, plus a built-in search UI.
- **Benchmarks**: latency p50/p95/p99 and QPS under concurrent load, ingestion
  throughput, ANN recall@10 against exact brute force, and nDCG@10 / recall@100 on
  public BEIR datasets for BM25 vs vector vs hybrid (± rerank).

## Why this is hard on one machine

Search at a million documents is easy with a cluster and hard on a laptop that is
also running other work. Three things fight each other:

1. **Memory.** 1M × 384-d float32 vectors is 1.5 GB before any index structure. An
   in-memory HNSW graph adds more on top. The index has to live on disk and stay
   compact, which is why it uses quantization (product or scalar), with full vectors
   kept on disk for an exact re-score of the top candidates.
2. **Recall vs latency.** Approximate nearest-neighbour search gives up some recall
   for speed. The knobs (partitions probed, re-score factor) trade one for the
   other, so the repo measures recall@10 against exact brute-force search instead
   of assuming it.
3. **Ingestion throughput.** Embedding is the slowest step by far. At 100 docs/s,
   1M documents take almost 3 hours. The pipeline batches on the GPU (Apple MPS),
   writes checkpointed shards, and can run in the background at a lower priority.

Hybrid retrieval exists because neither signal wins on its own: BM25 is strong on
exact terms (names, codes, rare words), and dense vectors are strong on paraphrase.
RRF fuses the two by rank, so it needs no score calibration between them.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion (offline, resumable)"]
        A[Public corpus<br/>HF / BEIR] --> B[Normalise + chunk]
        B --> C[Batch embed<br/>bge-small, MPS fp16]
        C --> D[(Checkpointed<br/>embedding shards)]
    end
    subgraph Index["Index build"]
        D --> E[(Vector index<br/>on-disk ANN + quantization)]
        B --> F[(BM25 index)]
    end
    subgraph Query["Query path"]
        Q[Query] --> QE[Embed query]
        QE --> E
        Q --> F
        E --> R[RRF fusion<br/>+ metadata filters]
        F --> R
        R --> X[Optional<br/>cross-encoder rerank]
        X --> API[FastAPI + search UI]
    end
```

## Design decisions

Each one is recorded with its reasoning in [`docs/decisions.md`](docs/decisions.md).

- **Separate the expensive step from the cheap ones.** Embeddings are written once,
  as checkpointed shards. Indexes are built from the shards and can be rebuilt with
  different settings without embedding again.
- **Embedded, on-disk indexes.** No Docker and no extra server process: the
  indexes are files on disk, opened by the API process.
- **Fusion by rank, not score.** RRF (k = 60) needs no tuning per corpus and is a
  strong baseline in the literature.
- **Measure, don't assume.** Recall is measured against exact search; relevance is
  measured on public qrels; latency is measured under concurrent load.
- **LLM steps are optional.** Search works with no LLM at all. Optional steps (query
  rewriting, LLM-as-judge labels) go through a provider interface over the
  headless Claude Code CLI, capped at about 100 calls per run.

## Benchmarks

All numbers below are **targets** until a benchmark script has measured them.

| Metric | Target |
|---|---|
| Corpus size | ≥ 1M passages on one 16 GB machine |
| Embedding throughput | target ≥ 1,000 passages/s |
| ANN recall@10 vs exact | target ≥ 0.95 |
| Hybrid query latency p95 (no rerank) | target < 50 ms |
| Hybrid nDCG@10 on BEIR | target ≥ the better of BM25 and vector alone |

## Roadmap

- [ ] Project skeleton: CLI, config, offline tests, CI
- [ ] Ingestion: download, normalise, chunk, resumable batch embedding
- [ ] Vector index + BM25 index
- [ ] Hybrid search: RRF, metadata filters, cross-encoder rerank
- [ ] FastAPI search API + search UI
- [ ] Benchmarks: latency/QPS, ingestion, ANN recall, BEIR relevance
- [ ] 100k-document quickstart, end to end
- [ ] Scale to ≥ 1M documents
- [ ] Optional LLM query rewriting via a provider interface

## Licence

Code: MIT. Datasets are downloaded by scripts and never committed; each keeps its
own licence, listed in [`docs/datasets.md`](docs/datasets.md).
