# Roadmap

`semantic-search-at-scale` is a hybrid search service: BM25 and dense vectors,
fused by rank, over millions of documents on one 16 GB machine, with
benchmarks anyone can reproduce. This file records direction. Claimable work
lives in GitHub Issues; decisions and their reasons are in
[`docs/decisions.md`](docs/decisions.md).

## Principles

- **One machine first.** Embedded, on-disk indexes; no database server to run.
  Scale out only where one machine runs out.
- **The expensive step runs once.** Embeddings are checkpointed shards; indexes
  are rebuilt from them, never by re-embedding.
- **Measure, don't assume.** Recall against exact search, relevance on public
  qrels, latency under concurrent load. Every published number comes from a
  script, with its command and hardware next to it.
- **Search never needs an LLM.** LLM steps are optional, budgeted and cached.
- **Safe to expose.** Auth, limits, metrics and traces are part of the service,
  not add-ons.

## Scale reached

See the benchmark tables in the README and the files in `benchmarks/results/`.

## Done

- **Corpora:** BEIR SciFact, NFCorpus and FiQA; MS MARCO passages as
  `msmarco-<N>` subsets or `msmarco-full`, fetched by HTTP range reads with a
  resumable on-disk cache; licences recorded per dataset.
- **Ingestion:** normalising and word-window chunking; resumable float16
  embedding shards with atomic writes; throttling; shard reuse across
  collections (`--reuse-from`); throughput recorded per shard.
- **Embedding backends:** sentence-transformers on MPS or CUDA in fp16,
  fastembed on the CPU, and a hash embedder for offline tests; model-specific
  query and passage prefixes.
- **Indexes:** LanceDB vectors with IVF_PQ (default), IVF_HNSW_SQ, IVF_SQ, IVF_RQ
  or IVF_FLAT, refine re-scoring and a `doc_id` scalar index; tantivy BM25 with
  English stemming.
- **Query path:** BM25 and vector retrieval in parallel, RRF fusion, optional
  cross-encoder rerank, metadata filters pushed down into both indexes,
  per-document grouping, pagination, per-stage timings in every response.
- **Updates:** idempotent upserts and deletes from the CLI and the admin API,
  per-chunk content hashes, index schema version checks, `reindex` to migrate
  and rebuild.
- **API:** search over GET and POST, collection info, document writes,
  `/healthz`, `/readyz`, `/metrics`, the search UI; API and admin keys, a
  token-bucket rate limiter, CORS, request-size limits, timeouts with a bounded
  worker pool.
- **Observability:** Prometheus metrics per route and per stage, OpenTelemetry
  spans per request and stage, JSON logs with request and trace ids.
- **Packaging:** a CPU-only, multi-stage, non-root Docker image; Docker Compose
  with `ingest` and `observability` profiles (Prometheus, Jaeger); CI with ruff,
  mypy, pytest with coverage and the Docker build.
- **Benchmarks:** ingestion throughput, BEIR relevance, ANN recall against
  exact brute force with an index-type sweep, closed-loop HTTP load,
  LLM-as-judge, an embedding-backend comparison, and the generated README
  section.
- **Optional LLM steps:** query rewriting (`semsearch search --rewrite`) and
  LLM-as-judge, through a locked-down provider interface over the headless
  Claude Code CLI.
- **Sharding:** one query fanned out across shard collections, in-process or
  remote over HTTP (`semsearch serve --shards`, `semsearch search --shards`),
  with each retriever's lists merged by score and then fused by RRF; documents
  routed by a jump hash of `doc_id` for the split (`--shard i/N`) and for
  upserts and deletes; per-shard timeouts, a minimum number of shards, partial
  results, per-shard metrics and spans.

## Next useful work

**Scale out**

- Resharding: move documents when the number of shards changes, instead of
  rebuilding the shards.
- Read replicas that pick up the writer's updates without a restart (reopen
  the indexes when the manifests change).
- Prometheus multiprocess mode, so `semsearch serve --workers N` reports
  metrics from every worker.

**Retrieval quality**

- Multi-vector or late-interaction retrieval (ColBERT-style) as a retriever or
  a rerank stage.
- A learned sparse model (SPLADE) as a third retriever in the fusion.
- A multilingual embedding model and a multilingual corpus to measure it on.

**Indexing and serving speed**

- A sweep of quantized on-disk HNSW indexes against IVF_PQ at the larger
  collection sizes.
- ANN index build on the GPU.
- Query caching for repeated queries, invalidated on writes.

**Operations**

- Streaming ingestion from a queue, feeding the upsert path continuously.
- Tenant isolation: per-tenant keys, filters and rate limits, or a collection
  per tenant.

Work is tracked in GitHub Issues. This file records direction, not claimable
tasks.
