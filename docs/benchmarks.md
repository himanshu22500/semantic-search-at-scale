# Benchmarks

How each benchmark measures what it measures, how to reproduce every table, and
what the numbers do and don't say. The numbers themselves are in the benchmark
tables in the README and in the JSON files in `benchmarks/results/`. This page
quotes none of them.

| Command | Measures | Writes |
|---|---|---|
| `semsearch bench ingest <name>` | Embedding throughput and index build time | `ingest-<name>.json` |
| `semsearch bench relevance <name>` | nDCG@10, recall@10/100, MRR@10 per mode on public qrels | `relevance-<name>.json` |
| `semsearch bench recall <name>` | ANN recall@10 against exact search, and vector search latency | `recall-<name or label>.json` |
| `semsearch bench load` | QPS and client latency under concurrent HTTP load | `load-<collection or label>.json` |
| `semsearch bench judge <name>` | LLM-as-judge precision@10 / nDCG@10 per mode | `judge-<name>.json` |
| `python scripts/embed_backends.py <name>` | Embedding backends compared: throughput, query latency, agreement | `embed-backends-<name>.json` |
| `semsearch bench report` | Regenerates the README's benchmark section from the JSON files | `README.md` |

All of them write to `benchmarks/results/` (relative to the working directory)
atomically.

## Ingest

`semsearch bench ingest <name>` re-runs nothing. It reads the manifests that
the real ingestion wrote while it ran (`chunks.json`, `embeddings.json`,
`vector.json`, `bm25.json`).

- **Model time vs wall time.** For each shard, `embeddings.json` records model
  time (the embedding call alone) and wall time (reading the shard, embedding,
  saving the `.npy`). Throughput is reported both ways: `chunks_per_sec` and
  `docs_per_sec` over model time, `wall_chunks_per_sec` and `wall_docs_per_sec`
  over wall time. The README table uses model time.
- **Documents per second** counts source documents, pro rata to the chunks
  embedded in this collection.
- **Reused shards are excluded.** Shards hard-linked from another collection
  (`--reuse-from`) were measured in the collection that embedded them, so they
  count in neither the chunks nor the seconds. The summary lists them
  separately (`shards_reused`, `reused_from`).
- **Index build**: LanceDB load time plus ANN training time, the `doc_id`
  scalar index, the tantivy build, and each index's size on disk.
- **Hardware** is the machine recorded in `embeddings.json`, where the
  embedding ran.

Don't benchmark a run made with `--max-rate`: the throttle's sleep is part of
the wall time.

## Relevance

`semsearch bench relevance <name>` evaluates each mode on the collection's
public qrels (BEIR test splits; the MS MARCO dev split for `msmarco-<N>`).

- **Queries.** Every query with at least one judgement of relevance > 0, or a
  seeded random sample of them (`--max-queries N`, `--seed`).
- **Document-level ranking.** Each query ranks up to 100 documents with
  `group_by_doc`: a document's best chunk stands for it, which is how BEIR and
  MS MARCO judge relevance.
- **Search parameters.** Each retriever fetches `--candidates` chunks (default
  300). `+rerank` modes rerank the top `--rerank-depth` fused chunks (default
  100). `nprobes`, `refine_factor` and `rrf_k` are the engine defaults (20, 4,
  60), recorded in `params`.
- **Modes** (`--modes`, default `bm25,vector,hybrid,hybrid+rerank`): BM25 alone,
  the vector index alone, RRF hybrid, and RRF hybrid followed by the
  cross-encoder. A `+rerank` mode ranks only the reranked chunks, so its
  recall@100 counts the documents among the top `--rerank-depth` fused chunks.
- **Metrics**, as BEIR (through pytrec_eval) defines them:
  - **nDCG@10**: gain = the graded relevance itself (not `2^rel - 1`),
    discount `log2(rank + 1)`, normalised by the ideal ordering of the judged
    documents.
  - **recall@100** (and recall@10): the share of the query's relevant
    documents (`rel > 0`) found in the top 100.
  - **MRR@10**: 1 / rank of the first relevant document, 0 if none in the top
    10.
  - Averages over the evaluated queries; a query with no results counts as 0.
- **Latency** is recorded per query, in process (no HTTP), after one untimed
  warm-up query per mode, with the mean time of each stage.

The README table shows nDCG@10 / recall@100 per mode, with the best nDCG@10 per
row in bold.

## ANN recall

`semsearch bench recall <name>` measures how much the approximate index gives
up against exact search, and what the vector search costs.

- **Ground truth.** An exact nearest-neighbour search done by brute force in
  numpy over the float16 embedding shards (cast to float32 and normalised:
  the same vectors LanceDB stores), never by the index under test. Shards are
  streamed and scored in blocks of rows against blocks of queries, keeping a
  running top k per query, so memory stays bounded at any collection size.
- **Integrity checks.** Chunk ids must equal row numbers, and the LanceDB table
  must be unchanged since it was built from the shards. A collection that took
  upserts or deletes is refused (rebuild it with `semsearch index`, which drops
  them).
- **Queries.** A seeded sample of the collection's real queries (`--queries`,
  default 500, `--seed`). When there are fewer, the rest are pseudo-queries:
  the first 8-12 words of randomly sampled chunks. They are embedded with the
  serving query embedder.
- **Recall@10 with ties.** Recall@10 is the overlap of the ANN top 10 with the
  exact top 10, with one correction. When several chunks tie for 10th place
  (duplicate passages, or texts the query shares nothing with), any of them is
  a correct answer. So a returned chunk whose exact score is within
  `tie_eps` (`1e-5`, cosine) of the exact 10th-best score stands in for a tied
  chunk it displaced. The returned chunks' exact scores are recomputed from the
  shards, not taken from the index. The plain overlap is reported next to it as
  `recall@10_strict`.
- **Baseline.** LanceDB's exact flat scan (index bypassed) on the first 50
  queries: its recall and latency show the cost of search without an index.
- **The sweep.** Every combination of `--nprobes` (default `5,10,20,40,80`) ×
  `--refine` (default `1,4,10`) on the collection's current index. With
  `--index-types IVF_PQ,IVF_HNSW_SQ,...`, each listed type is built in turn
  with the default parameters (√n partitions, dim/8 sub-vectors for PQ), swept,
  and the original index from `vector.json` is restored at the end. Don't sweep
  index types on a collection that is being served.
- **Latency** is the vector search call alone, in process, one query at a time,
  after one untimed warm-up query, with p50/p95/p99.

The README table shows, per collection and index type, only the rows on the
recall/latency frontier (no other row has both higher recall and lower p50).
The JSON has the full sweep, the index sizes and build times.

## Load

`semsearch bench load` drives a running `semsearch serve` over HTTP
(`GET /api/search`, k = 10).

- **Closed loop.** For each (mode, concurrency) pair, `concurrency` asyncio
  workers share one HTTP client; each sends its next query as soon as the
  previous one answers. Offered load adapts to the server's speed, so this
  measures latency at a given concurrency, not at a fixed arrival rate.
- **Warmup.** The first `--warmup` seconds (default 2) of each run are not
  measured; then `--duration` seconds (default 20) are.
- **Client-side latency.** What the client saw, end to end, for successful
  requests: p50, p95, p99 and max. The server's own `timings_ms` are averaged
  alongside (`server_ms`).
- **QPS** = successful (HTTP 200) responses completed inside the measured
  window, per measured second. Other responses count as errors, by status code
  and error type.
- **Queries** are the collection's queries (`--collection`, default
  `SEMSEARCH_COLLECTION`), cycled in a seeded shuffled order.
- **Modes** (`--modes`, default `bm25,vector,hybrid,hybrid+rerank`) and
  **concurrency levels** (`--concurrency`, default `1,8,32`).

Run the server under test with `SEMSEARCH_RATE_LIMIT_RPS=0`, or the rate limiter
caps the QPS. Pass `--api-key` (or `SEMSEARCH_BENCH_API_KEY`) if auth is on.
The `+rerank` modes need a server started with the reranker (the default).

**Caveat: the load generator runs on the same machine as the server** when run
as shown below. It competes with the server for CPU, so the numbers understate
what a server with the machine to itself would do.

## LLM-as-judge

`semsearch bench judge <name>` compares the modes without qrels. Public qrels
are sparse (MS MARCO judges very few passages per query), so a good passage
nobody judged counts as a miss.

- For each sampled query (`--queries`, default 25, `--seed`), every mode
  (`--modes`, default `bm25,vector,hybrid`) returns its top 10 documents.
- The union of those documents is pooled, sorted by document id (so the judge
  sees no hint of which mode found what), truncated to 1,200 characters per
  passage, and graded in **one Claude call per query**: 0 not relevant,
  1 partially relevant, 2 answers the query. The call is locked down (no tools)
  and the passages are marked as data.
- Each mode gets precision@10 (share of its top 10 graded ≥ 1) and nDCG@10 with
  the grades as gains and the whole judged pool, best first, as the ideal.
- **Budget: at most 100 calls.** `--queries` above `SEMSEARCH_LLM_MAX_CALLS`
  (default 100) is refused before any call.
- **Cached.** Labels are cached in `data/llm-cache.jsonl` by a hash of the
  model, the prompt version and the input, so a repeated run costs nothing.
  `llm_calls` in the result says how many calls were really made.

Judge results are not rendered by `semsearch bench report`, and their JSON does
not carry the `metadata` block described below.

## Embedding backends

`scripts/embed_backends.py` embeds a fixed sample of a collection's chunks with
each backend (default `sentence-transformers:mps,sentence-transformers:cpu,fastembed:cpu`)
and records passage throughput, single-query latency, and the mean and minimum
cosine similarity of each backend's vectors against the first backend's. The
decision to embed in bulk on the GPU and embed queries on the CPU rests on it
(see [`decisions.md`](decisions.md)). It needs the `gpu` extra.

## Reproducibility

- **Fixed seeds.** Every sampled set uses `--seed` (default 13): relevance
  query samples, recall queries and pseudo-queries, the load test's query
  order, judge queries, the embedding-backend sample.
- **Parameters.** Every result records the parameters it ran with (`params`).
- **Metadata.** Each JSON from `bench ingest`, `relevance`, `recall`, `load` and
  `scripts/embed_backends.py` carries a `metadata` block:
  - `timestamp` and `command` (the command line, with the program's directory
    dropped);
  - `seed` and `params`;
  - `hardware`: machine, OS, Python, CPU count, and on macOS the chip, RAM and
    OS version;
  - `load_avg`: the system load average when the run ended (the machine is
    shared);
  - `versions` of the packages that shape the numbers: the package itself,
    `lancedb`, `pylance`, `tantivy`, `numpy`, `pyarrow`, `fastembed`,
    `onnxruntime`, `torch`, `sentence-transformers`;
  - `git`: the short commit hash and whether tracked files had uncommitted
    changes.
- **What is not seeded.** The ANN index build (k-means and PQ training inside
  LanceDB) takes no seed from this code, so a rebuilt index can differ slightly.

### Reproducing each table

Install with `uv sync --extra gpu` on a GPU host (embedding uses the GPU when the
extra is present), `uv sync` otherwise.

**Relevance (BEIR):**

```bash
for c in scifact nfcorpus fiqa; do
  uv run semsearch build "$c"
  uv run semsearch bench relevance "$c"
done
```

**Ingestion, ANN recall and relevance at scale (MS MARCO):**

```bash
uv run semsearch download msmarco-1m
uv run semsearch ingest msmarco-1m
uv run semsearch index msmarco-1m
uv run semsearch bench ingest msmarco-1m
uv run semsearch bench recall msmarco-1m
uv run semsearch bench recall msmarco-1m --index-types IVF_PQ,IVF_HNSW_SQ,IVF_RQ --label msmarco-1m-index-types
uv run semsearch bench relevance msmarco-1m
```

**Latency and throughput:**

```bash
SEMSEARCH_RATE_LIMIT_RPS=0 uv run semsearch serve --collection msmarco-1m &
# wait for http://127.0.0.1:8000/readyz to answer 200
uv run semsearch bench load --collection msmarco-1m
```

`scripts/load_bench.sh` does the same in one step: it starts the server on
port 8765 with no rate limit and no auth, waits for `/readyz`, runs the load
test and stops the server. Server settings come from the environment, so a
before/after comparison is two runs with different variables and labels:

```bash
scripts/load_bench.sh msmarco-1m                     # label, concurrency, duration: optional args
LABEL=msmarco-1m-threads4 SEMSEARCH_QUERY_THREADS=4 scripts/load_bench.sh msmarco-1m
```

**Sharded against one collection.** Build the same corpus as N shards, then
run the load test against a router over them with `SHARDS`, under a label of
its own. The router takes the queries from the unsplit collection, so both runs
send the same queries:

```bash
uv run semsearch build msmarco-1m --shard 0/2
uv run semsearch build msmarco-1m --shard 1/2
scripts/load_bench.sh msmarco-1m msmarco-1m "1,8,32" 20
SHARDS=msmarco-1m-shard-0-of-2,msmarco-1m-shard-1-of-2 \
    scripts/load_bench.sh msmarco-1m msmarco-1m-sharded-2 "1,8,32" 20
```

With local shards the router and every shard share one machine, so this
measures the cost of the fan-out and the merge, not the gain from more
machines. For that, serve the shards on their own machines and list their
URLs in a shard map. A router response's `shards[].ms` and the `fanout` stage
in `timings_ms` show the time spent waiting for the shards.

**LLM-as-judge** (needs the `claude` CLI, signed in):

```bash
uv run semsearch bench judge msmarco-1m --queries 25
```

**Embedding backends:**

```bash
uv run python scripts/embed_backends.py msmarco-1m --sample 4096
```

**The README section:**

```bash
uv run semsearch bench report
```

`bench report` reads every `ingest`, `relevance`, `recall` and `load` JSON in
`benchmarks/results/` and rewrites only the README text between
`<!-- BENCHMARKS:START -->` and `<!-- BENCHMARKS:END -->`. It stops with an
error if the markers are missing. Each table is followed by the exact command
of every row, the hardware, the load average, the commit and the date. Never
edit that section by hand; edit or re-run the benchmarks.

### Raising the scale

- **Collection size.** `msmarco-<N>` takes the first N passages of MS MARCO:
  digits with an optional `k` or `m` suffix (`msmarco-250k`, `msmarco-2m`,
  `msmarco-5000000`). `msmarco-full` is all 8,841,823 passages. A full local
  copy of the BEIR MS MARCO corpus at `data/raw/msmarco/corpus.parquet` is read
  directly instead of range-reading it.
- **Reuse embeddings.** The first N passages are the same in every MS MARCO
  collection, so a larger collection can reuse a smaller one's shards:

  ```bash
  uv run semsearch download msmarco-full
  uv run semsearch ingest msmarco-full --reuse-from msmarco-1m
  uv run semsearch index msmarco-full
  ```

  Every full shard of the smaller collection is identical and is hard-linked.
  Its last, partial shard differs and is embedded again. The model must be the
  same.
- **Index parameters.** `semsearch index <name> --index-type ... --partitions N --sub-vectors M`
  (defaults: `IVF_RQ`, √n partitions; `IVF_PQ` uses dim/8 sub-vectors). Query-time knobs:
  `SEMSEARCH_NPROBES`, `SEMSEARCH_REFINE_FACTOR`. Sweep them with
  `bench recall`.
- **The model.** Set `SEMSEARCH_EMBED_MODEL` and re-embed with
  `semsearch ingest <name> --force`, then `semsearch index <name>`. See
  [`extending.md`](extending.md#adding-an-embedding-model).
- **Shard size.** `SEMSEARCH_SHARD_SIZE` (chunks per shard, the unit of resume
  and of streaming) is fixed when a collection is first chunked.

## Caveats

- **The MS MARCO subsets are easier than the full collection.** A
  `msmarco-<N>` collection keeps only the dev queries whose judged passages are
  all inside the first N passages, and it has fewer distractors. Its relevance
  numbers are not comparable with published results on the full collection of
  8,841,823 passages.
- **The machine is shared.** The benchmarks run on a 16 GB machine that also
  runs other work. Each result records the load average at the end of the run;
  compare runs with that in mind.
- **The load generator shares the machine with the server** (see [Load](#load)).
- **Different latencies measure different things.** Relevance latency is
  in-process for the whole search; recall latency is the vector search call
  alone, one query at a time; load latency is client-side over HTTP under
  concurrency. Don't compare them with each other.
- **Qrels are sparse.** A relevant but unjudged passage counts as a miss. The
  LLM-as-judge comparison exists for that reason, on a small sample.
