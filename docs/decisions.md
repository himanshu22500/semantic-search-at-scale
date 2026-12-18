# Decisions

Durable decisions and the reasons behind them, newest first. Each entry gives
the context, the decision and why, and the alternatives considered. A new
decision that replaces an old one gets its own entry; the old entry stays.

The earliest entries record the design of the first release. They are
listed in reverse order of the build.

## 2026-12-18 — Sharded search: shards return per-retriever lists; the router merges them by score, then fuses

**Context.** A collection is served by one process on one machine. To search a
corpus split across several collections or machines, one query has to reach
every shard, and the answers have to become one ranking with the same paging,
grouping and rerank as a single collection. Every document also needs a fixed
shard, so that updates and deletes find it.

**Decision.**

- **Routing.** `shard_for(doc_id, N) = jump_hash(blake2b_64(doc_id), N)`
  (`sharding.py`). Splitting a corpus (`--shard i/N`) and every write through
  the router use it. A split shard records its source, position and routing
  in `shard.json`, and the router refuses a shard map that lists it in the
  wrong place.
- **Merge.** Each shard answers with its BM25 list and its vector list,
  unfused (`SearchEngine.retrieve`, `POST /api/retrieve`), each as deep as one
  collection would fetch: `max(offset + k, candidates)`, and at least
  `rerank_depth` with rerank. The router merges each retriever's lists across
  the shards by raw score, keeps the global top `depth`, then fuses them with
  RRF, reranks once, groups by document and pages exactly as
  `SearchEngine.search` does.
- **Failures.** Each shard has its own timeout. A search needs `min_shards`
  answers (default: every shard). With fewer it fails with HTTP 503; otherwise
  it returns what it has, marked `partial`, with a status and timing for every
  shard.

**Why.**

- Merging per-retriever lists reproduces the single-collection ranking. A
  document lives on exactly one shard, so a retriever's global top `depth` is
  inside the union of the shards' top `depth` lists. Cosine similarities come
  from one model and compare across shards, so the merged vector list is the
  list one collection would return; a test checks this against the unsplit
  collection. BM25 scores use per-shard statistics (document frequencies,
  average length). With hash routing every shard is a random sample of the
  corpus, so those statistics approach the global ones as shards grow. This is
  the same approximation as Elasticsearch's default `query_then_fetch`. On
  very small shards the BM25 order can differ from one collection's.
- RRF over each shard's fused list would rank by position within a shard: the
  first hit of every shard would tie for first place, whether or not that
  shard holds anything relevant, and the shards would interleave round-robin.
  The shards' RRF scores are relative to each shard, so they can't be merged
  either.
- One rerank, in the router: the cross-encoder sees the same top
  `rerank_depth` chunks as with one collection, and its cost does not grow
  with the number of shards.
- Jump consistent hashing needs no table to store or share, and when N grows
  to N + 1 it moves only the documents the new shard takes, about 1/(N + 1)
  of them; `hash % N` would move almost all. blake2b because Python's `hash()`
  is salted per process.
- `min_shards` defaults to every shard, so partial results are an explicit
  choice of whoever writes the shard map; the `partial` flag and the shard
  report make them visible to the caller.

**Trade-offs.** Each shard sends two lists of `depth` chunks with their text
instead of one page. Each remote shard embeds the query itself (local shards
share one embedder). BM25 is approximate on small or skewed shards. Changing N
re-routes documents, and there is no resharding tool: rebuild the shards. A
write that fails on one shard may have succeeded on others; writes are
idempotent, so the caller retries the whole request.

**Alternatives considered.** RRF over the shards' fused lists, or a merge by
their RRF scores (both above). Global BM25 statistics collected in a first
round trip per query (a second round trip on every query). Each shard
reranking its own top hits, merged by cross-encoder score (N times the model
passes). Range or table-based routing (a table to keep consistent across
machines). `hash % N` (moves almost every document when N changes).

## 2026-12-07 — Default ANN index: IVF_RQ, nprobes 80, refine 4; one ONNX thread per query

**Context.** The first default (IVF_PQ, 48 sub-vectors, `nprobes = 20`,
`refine_factor = 4`) reached recall@10 0.847 against exact search on
`msmarco-1m` (`benchmarks/results/recall-msmarco-1m.json`). The sweep showed
that a query's ANN time barely changed between `nprobes = 5` and `80`: it is
mostly fixed per-query overhead, not the partition scan.

**Decision.** Default to `IVF_RQ` (RaBitQ codes, about one bit per dimension),
`nprobes = 80`, `refine_factor = 4`. In the index-type sweep
(`benchmarks/results/recall-msmarco-1m-index-types.json`) it had the best
recall/latency frontier of IVF_RQ, IVF_SQ and IVF_HNSW_SQ: recall@10 0.966 at
p50 6.0 ms per ANN call. The API also runs query embedding and CPU rerank with
one ONNX thread per call (`SEMSEARCH_QUERY_THREADS`), because requests already
run in parallel.

**Trade-off.** End to end (`load-msmarco-1m-before.json` vs
`load-msmarco-1m.json`), hybrid latency at concurrency 1 stayed level, and
throughput at concurrency 16 fell (141 → 114 QPS) for the recall gain. Both
runs were on a shared machine, so the load averages in the files matter.

**Alternatives.** Keep IVF_PQ with `nprobes = 80`, `refine_factor = 10` (recall
0.939); IVF_HNSW_SQ (similar recall, slower and larger to build).

## 2026-12-07 — A CPU-only Docker image; GPU ingestion runs on the host

**Context.** The image has to serve indexes and run small ingestion jobs. Bulk
embedding is far faster on a GPU, but PyTorch makes an image much larger, and
the reference GPU (Apple MPS) is not reachable from a Linux container anyway.

**Decision.** The image installs the project without the `gpu` extra: no torch,
no sentence-transformers. Query embedding and the cross-encoder run on
fastembed (ONNX Runtime) on the CPU, and the image sets
`SEMSEARCH_EMBED_BACKEND=fastembed` and `SEMSEARCH_RERANK_BACKEND=fastembed`.
Large collections are embedded on a GPU host with `uv sync --extra gpu` and the
collection directory is copied into the volume. The image is multi-stage, runs
as a non-root user, and every locked dependency ships a manylinux wheel, so the
build needs no compiler.

**Why.** The image stays small and builds quickly in CI. Because the CPU and
GPU backends produce matching vectors for the same model (see the embedding
backends entry), an index built on a GPU host is served unchanged by the CPU
image.

**Alternatives considered.** A CUDA image (large, and no help on Apple
hardware). Two images, CPU and GPU (twice the build and test matrix for a path
that runs once per collection).

## 2026-12-07 — Optional LLM steps through headless Claude Code, behind a provider interface

**Context.** Two steps benefit from an LLM: rewriting natural-language
questions into keyword-rich queries, and judging relevance where public qrels
are sparse. Search itself must never depend on one.

**Decision.** LLM calls go through `LLMProvider` (`llm/provider.py`). The one
provider runs the headless Claude Code CLI (`claude -p`) with the owner's
sign-in, locked down: no tools (`--tools ""`), no MCP servers
(`--strict-mcp-config`), no hooks (`disableAllHooks`), no session persistence,
a task-specific system prompt, an empty temporary working directory, the prompt
on stdin, and API-key variables removed from its environment. The default model
is `claude-opus-5-5` (`SEMSEARCH_LLM_MODEL=claude-code:claude-opus-5-5`). A run
makes at most `SEMSEARCH_LLM_MAX_CALLS` calls (default 100), counted when each
call starts. Answers are cached on disk (`<data_dir>/llm-cache.jsonl`), keyed by
model, task version and input. Fable models are refused, in the settings
validator and in the provider. On any LLM failure, query rewriting falls back
to the original query.

**Why.** No API keys to manage. Prompts carry untrusted corpus text, so the
model gets nothing it could act with. The budget and the cache bound what a run
costs, and a repeated run costs nothing. The interface keeps the steps testable
offline with `FakeProvider`.

**Alternatives considered.** Calling a model API directly (keys to store and
rotate). An LLM in the query path, for example for every query rewrite (latency,
cost and a hard dependency on an external service for search).

## 2026-12-07 — API hardening in-process; Prometheus and OpenTelemetry for observability

**Context.** The API must be safe to expose behind a proxy and observable in
production, without requiring an API gateway, a service mesh or a separate
rate-limit store.

**Decision.** In the process:

- API keys in `X-API-Key` or `Authorization: Bearer`, compared in constant
  time; separate admin keys for writes, and writes disabled when none are set.
- A token-bucket rate limiter per key (or per client IP when auth is off), with
  bounded memory.
- Request limits: body size, query length, `k`, `offset`, filter values,
  documents per write; unknown fields rejected.
- Timeouts with a bounded worker pool: at most `search_workers` searches run at
  once, and the wait for a slot counts against `request_timeout_s`, so overload
  sheds requests instead of queueing them.
- A strict Content-Security-Policy on the search UI.
- Prometheus metrics per route and per query stage; OpenTelemetry spans per
  request and per stage, exported over OTLP; one-line JSON logs with request and
  trace ids.

**Why.** It suits a single instance, or a small fleet behind a reverse proxy
that terminates TLS. Every limit is a setting with a safe default, and every
stage of a slow query is visible in the response, the metrics and the trace.

**Alternatives considered.** Delegating auth and rate limits to a gateway
(another component to run for a single instance; a gateway can still be added
in front). A shared limiter in Redis (exact global limits across replicas, at
the cost of a server; the proxy can provide a global limit instead).

## 2026-12-07 — Scale corpus: MS MARCO passages by range reads; relevance on SciFact, NFCorpus and FiQA

**Context.** Scale testing needs millions of real passages with real queries;
relevance testing needs graded qrels on varied domains. The full MS MARCO
corpus is large to download when a run needs only part of it.

**Decision.** The scale corpus is the BEIR copy of MS MARCO passages on Hugging
Face. Collection `msmarco-<N>` is the first N passages; `msmarco-full` is all
8,841,823. Only the parquet row groups that hold those passages are fetched,
with HTTP range reads, and each is cached on disk so downloads resume. A dev
query is kept only when every passage judged for it is inside the subset. That
makes a subset easier than the full collection, and the docs say so wherever its
numbers appear. Relevance is measured on the BEIR test sets of SciFact,
NFCorpus and FiQA.

**Why.** Range reads make `msmarco-100k` a short download and let every larger
collection reuse what smaller ones fetched. Keeping only fully covered queries
keeps the qrels correct for the subset. The three BEIR sets cover scientific
claims, medical questions and financial opinion, each small enough to evaluate
every mode quickly.

**Alternatives considered.** Downloading the whole corpus for every size. A
random sample of passages (it breaks the prefix property that lets collections
share shards). Keeping every dev query (its relevant passages would mostly be
missing from a subset).

## 2026-12-07 — The LanceDB table is the system of record; schema version 1 with a reindex path

**Context.** Documents change after the initial build. Edits and deletes must
reach both indexes, an upsert of unchanged content should cost nothing, and a
later change to the on-disk layout must not silently break existing
collections.

**Decision.**

- After the build, the LanceDB table (text, metadata, content hash and vector
  of every chunk) is the system of record. The tantivy index is derived from it
  and can be rebuilt from it at any time.
- Every chunk carries `content_hash = blake2b(title, text, source)`. A document
  whose ordered chunk hashes match the stored ones is skipped. In a changed
  document, chunks whose hash is already stored keep their stored vector. Only
  new content is embedded.
- Writes go to LanceDB first, then tantivy. If a process dies between them,
  `reindex --bm25-only` repairs BM25 from the table.
- `SCHEMA_VERSION = 1` names the layout of the table columns and the tantivy
  schema. Both manifests record it, and both indexes check it on open; a
  mismatch raises `SchemaVersionError` and names `semsearch reindex`.
  `reindex` migrates the table (version 1 adds `content_hash`), rebuilds BM25
  from the table, retrains the ANN index and compacts.

**Why.** One source of truth makes recovery simple. Content hashes make
upserts idempotent and cheap for small edits to long documents. A version check
fails loudly at start-up instead of returning wrong results.

**Alternatives considered.** Treating the embedding shards as the source of
truth (every update would mean rewriting shards and rebuilding). Re-embedding
every chunk of an edited document (wasted model time). No version check
(silent breakage after an upgrade).

## 2026-12-07 — Ingestion as checkpointed float16 shards, separate from the indexes

**Context.** Embedding is by far the slowest step. A job over millions of
passages runs for hours on a machine shared with other work, and it will be
interrupted. Index settings need tuning after the embeddings exist.

**Decision.** `ingest` writes fixed-size chunk shards, then one float16 `.npy`
embedding shard per chunk shard. Each shard is written to a temporary file and
renamed, and the manifest is updated atomically after it, so a killed job loses
at most the shard in progress and resumes where it stopped. The indexes are
built from the shards by a separate command and can be rebuilt with other
settings without re-embedding. `--reuse-from` hard-links embedding shards from
another collection when the chunk shard is identical and the model is the same;
`msmarco-1m` is a prefix of the larger MS MARCO collections, so their first
shards are reused.

**Why.** Resume at shard granularity, at the cost of one shard of rework. Index
experiments (types, partitions, sub-vectors) cost minutes instead of a
re-embed. float16 halves the shard size, and the shards double as the
brute-force ground truth for the recall benchmark.

**Alternatives considered.** Writing vectors straight into the vector store
(no resume point that survives a rebuild, and every index change re-embeds).
float32 shards (twice the disk for no retrieval benefit). One file per
collection (no resume).

## 2026-12-07 — Chunk by 256-word windows with a 32-word overlap; documents keep their best chunk

**Context.** The embedding model reads at most 512 tokens, and many corpora
contain documents longer than that. Retrieval works on chunks, but BEIR and MS
MARCO judge whole documents.

**Decision.** Text is split into windows of 256 words that overlap by 32
(`SEMSEARCH_CHUNK_WORDS`, `SEMSEARCH_CHUNK_OVERLAP`). The last window ends at
the last word and keeps the full width when it can. The title is prepended to
every chunk's embedding input. Document-level results (`group_by_doc`, used by
the relevance benchmark) keep the best-ranked chunk of each document.

**Why.** 256 words of typical English text, plus the title, fit the 512-token
limit, so the model sees the whole chunk. The overlap keeps a sentence that
straddles a boundary whole in one chunk. Word windows need no tokenizer at
chunking time. Short passages, such as most of MS MARCO's, stay one chunk.

**Alternatives considered.** Token windows (tied to one tokenizer, so chunks
would change with the model). Sentence or paragraph splitting (uneven chunk
sizes, corpus-specific rules). No chunking (silent truncation of long
documents).

## 2026-12-07 — Filters pushed down into both retrievers

**Context.** Searches can be restricted by `source`, `doc_id` and chunk length.
A post-filter keeps only what survived from an unfiltered top k, so a selective
filter returns a short or empty page.

**Decision.** Filters are applied inside each retriever: a SQL `where` with
`prefilter=True` in LanceDB, and term-set and range clauses combined with the
text query as `Must` clauses in tantivy, each at constant score 0 so BM25 scores
don't change. `source` and `doc_id` are indexed as raw terms and `n_words` as an
integer for this.

**Why.** Each retriever returns its full depth of matching chunks, so fusion and
rerank see enough candidates whatever the filter's selectivity.

**Alternatives considered.** Post-filtering the fused list (short pages).
Over-fetching and then filtering (an arbitrary multiplier, still short pages for
selective filters, and slower for every query).

## 2026-12-07 — Fusion by reciprocal rank fusion with k = 60

**Context.** Hybrid search has to merge two ranked lists whose scores live on
different scales: BM25 is unbounded and corpus-dependent, cosine similarity
lies in [-1, 1].

**Decision.** Reciprocal rank fusion (Cormack, Clarke and Büttcher, SIGIR
2009): `score(d) = Σ 1 / (k + rank(d))` over the lists that contain `d`, with
`k = 60` (`SEMSEARCH_RRF_K`). Each hit keeps its rank and raw score from every
stage, so the response shows why it ranks where it does.

**Why.** RRF uses ranks only, so there is no score calibration between BM25
and cosine, no per-corpus tuning, and no training data. It is a strong baseline
in the literature. `k = 60` is the value from the paper.

**Alternatives considered.** A weighted sum of normalised scores (min-max or
z-score normalisation per query, plus a weight to tune per corpus). A learned
fusion model (needs training data per domain).

## 2026-12-07 — Keyword index: tantivy

**Context.** BM25 over millions of chunks must answer in milliseconds, live in
the API process, filter on metadata, and accept deletes for updates.

**Decision.** tantivy (Rust, through its Python bindings): BM25 scoring,
block-max WAND for top-k queries, memory-mapped segments, delete by term. Title
and text use the English stemmer. User text is never parsed as query syntax:
the query is reduced to lower-case words before it reaches tantivy, so `AND`,
`field:`, quotes and brackets in a query are just words.

**Why.** Block-max WAND skips blocks of postings that cannot reach the top k,
so queries with common terms stay fast on a large index. Memory-mapped segments let the OS
page cache decide what stays in RAM. Delete by `doc_id` term makes upserts
simple. Reducing queries to words removes query-syntax injection and parse
errors on odd input.

**Alternatives considered.** SQLite FTS5 (no WAND, so queries with common
terms get slow at millions of rows). Postgres full-text search (`ts_rank` is
not BM25, and it needs a database server). Elasticsearch or OpenSearch (a
cluster to run for one index).

## 2026-12-07 — Vector store: LanceDB with IVF_PQ and refine

**Context.** Millions of 384-d vectors must fit on one 16 GB machine alongside
other work, support metadata filters and incremental updates, and need no
server process.

**Decision.** LanceDB, embedded, storing the table in the on-disk Lance
columnar format. It offers IVF_PQ, IVF_HNSW_SQ, IVF_SQ, IVF_RQ and IVF_FLAT
indexes, SQL prefilters, a scalar index (used on `doc_id`), and versioned tables
with delete, add and optimize. The default index is IVF_PQ with √n partitions
and dim/8 sub-vectors (48 bytes per vector at 384-d), with `refine_factor`
re-scoring the top candidates against the full float32 vectors on disk. The
index types are swept in the recall benchmark (`--index-types`).

**Why.** Embedded means no server to run and feed; the index is files that the
API opens. PQ codes keep the index small in RAM, and refine recovers the recall
PQ gives up, reading full vectors only for a few candidates. Prefilters make
filter pushdown native. Versioned tables give updates and a rollback path.

**Alternatives considered.**

- Qdrant: a separate server process to run, feed and keep in sync.
- pgvector: needs a Postgres server, and HNSW performs best with the graph in
  shared buffers, which competes for RAM.
- FAISS or hnswlib: in-memory index libraries, with no storage, filters or
  updates of their own; all three would have to be built around them.

## 2026-12-07 — Bulk embedding on the GPU with sentence-transformers; queries on the CPU with fastembed

**Context.** Ingestion embeds millions of chunks and needs the fastest backend
available. Serving embeds one short query at a time and must not compete with
ingestion for the GPU, and the Docker image should not need torch.

**Decision.** Bulk embedding uses sentence-transformers on the GPU (Apple MPS,
or CUDA) in fp16; `SEMSEARCH_EMBED_BACKEND=auto` picks it when the `gpu` extra
is installed. Online query embedding uses fastembed (ONNX Runtime) on the CPU
(`SEMSEARCH_QUERY_EMBED_BACKEND=fastembed`). Both use the same model, the same
query and passage prefixes, and L2-normalised output, so they produce matching
vectors. `scripts/embed_backends.py` checks this: it embeds a fixed sample with
each backend and records throughput, query latency, and the mean and minimum
cosine similarity of each backend's vectors against the GPU's, in
`benchmarks/results/embed-backends-<collection>.json`.

**Why.** The GPU stays free for ingestion while the API serves. A single short
query is cheap on the CPU. The CPU-only Docker image (no torch) can serve
indexes built on a GPU host.

**Alternatives considered.** GPU for queries as well (contention with
ingestion, and torch in the serving image). fastembed for bulk ingestion too
(CPU-bound; it remains the fallback without the extra).

## 2026-12-07 — Embedding model: BAAI/bge-small-en-v1.5

**Context.** One machine has to embed millions of passages in hours, not days,
and the vectors have to fit in RAM as compressed codes.

**Decision.** `BAAI/bge-small-en-v1.5`: 384 dimensions, 33M parameters
(`SEMSEARCH_EMBED_MODEL`). Queries carry the BGE instruction prefix
`Represent this sentence for searching relevant passages: `; passages are
embedded without it, as the model card says.

**Why.** It has good BEIR quality for its size and runs fast on Apple Silicon.
384 dimensions keep vectors, PQ codes and shards small. fastembed supports it,
so the CPU query path and the CPU-only image work with it.

**Alternatives considered.** `all-MiniLM-L6-v2` (faster, but weaker on
retrieval). Larger models such as the base and large BGE or E5 variants (too
slow to embed millions of documents on one machine, and larger vectors).
