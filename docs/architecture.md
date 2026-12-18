# Architecture

`semantic-search-at-scale` is one Python package, `semsearch`, with two faces:

- **The `semsearch` CLI** downloads corpora, embeds them and builds the indexes
  (offline work), and runs the benchmarks.
- **`semsearch serve`** runs the FastAPI search API and the search UI over one
  built collection, or, given a shard map, as a router over several
  ([Sharded search](#sharded-search)).

Both indexes are embedded libraries that keep their data in files: LanceDB for
vectors and tantivy for BM25. There is no database server to run. The API
process opens the files of one collection and answers queries from them.

Why each component was chosen is in [`decisions.md`](decisions.md). How to run
it is in [`operations.md`](operations.md).

## Components and data flow

```mermaid
flowchart LR
    subgraph offline["Offline: semsearch CLI"]
        HF[("Hugging Face<br/>BeIR/*")] -->|download| DL["corpus.parquet<br/>queries.parquet<br/>qrels.tsv"]
        DL -->|"ingest: prepare"| CH["chunks/shard-*.parquet"]
        CH -->|"ingest: embed"| EMB["emb/shard-*.npy<br/>float16"]
        CH -->|"index: bm25"| BM[("tantivy<br/>bm25/")]
        CH -->|"index: vector"| LA[("LanceDB<br/>lance/")]
        EMB -->|"index: vector"| LA
    end
    subgraph online["Online: semsearch serve"]
        CL["Client or search UI"] --> MW["Access log, CORS,<br/>body limit"]
        MW --> AU["API key check,<br/>rate limit"]
        AU --> SE["SearchEngine"]
        SE --> QE["Query embedder<br/>fastembed, CPU"]
        QE -->|ann| LA
        SE -->|bm25| BM
        SE --> FU["RRF fusion"]
        FU --> RR["Cross-encoder rerank<br/>(optional)"]
        AU -->|"admin keys"| UP["updates.py:<br/>upsert, delete"]
        UP --> LA
        UP --> BM
    end
    LA -->|reindex| BM
```

| Module | Role |
|---|---|
| `datasets.py` | Downloads a corpus from Hugging Face into one layout and records its licence. |
| `text.py` | Normalises text and splits it into overlapping word windows. |
| `ingest.py` | `prepare` (chunk into shards) and `embed` (embed shards, resumably). |
| `embed.py` | The `Embedder` protocol and its backends: sentence-transformers, fastembed, hash. |
| `collection.py` | The on-disk layout of a collection, atomic JSON manifests, the schema version. |
| `vector_index.py` | The LanceDB table and its ANN index (`VectorIndex`). |
| `bm25.py` | The tantivy index (`BM25Index`). |
| `filters.py` | Metadata filters and their translation into each index's own query form. |
| `fusion.py` | Reciprocal rank fusion, and the merge of one retriever's lists from several shards. |
| `rerank.py` | The `Reranker` protocol and its cross-encoder backends. |
| `search.py` | `SearchEngine`: the query path, stage by stage; `retrieve` runs the retrieval stages alone. |
| `sharding.py` | Routing a `doc_id` to its shard; splitting a corpus into shard collections. |
| `router.py` | Sharded search: the shard map, local and remote shards, fan-out, the merge, routed writes. |
| `updates.py` | Incremental upserts and deletes, and `reindex`. |
| `api.py` | The HTTP API, the search UI and the request middleware. |
| `security.py` | API keys, the token-bucket rate limiter, the request-body limit. |
| `observability.py` | Per-stage timings, Prometheus metrics, OpenTelemetry spans, JSON logs. |
| `metrics.py` | Ranking metrics (nDCG, recall, MRR) and percentiles for the benchmarks. |
| `bench/` | The benchmark commands and the README report. |
| `llm/` | Optional LLM steps (query rewriting, LLM-as-judge) behind a provider interface. |

## On-disk layout of a collection

Every collection lives in its own directory under `SEMSEARCH_DATA_DIR`
(default `data/`):

```
data/collections/<name>/
  corpus.parquet  queries.parquet  qrels.tsv  dataset.json   (datasets.py)
  chunks/shard-00000.parquet ...   chunks.json               (ingest: prepare)
  emb/shard-00000.npy ...          embeddings.json           (ingest: embed)
  lance/                           vector.json               (index: vector)
  bm25/                            bm25.json                 (index: bm25)
  shard.json                       (only in a shard of another collection)
```

- Chunk shard `i` and embedding shard `i` hold the same rows in the same order.
  (These are the files of one collection. A *search shard*, below, is a whole
  collection.)
  `chunk_id` is the global row number across shards.
- `lance/` holds one LanceDB table, `chunks` (on disk: `lance/chunks.lance/`).
- Each step writes its JSON manifest atomically (temporary file, then
  `os.replace`), so a crash never leaves half a manifest.
- `vector.json` and `bm25.json` carry the index `schema_version`.

Other files under the data directory:

| Path | What |
|---|---|
| `data/raw/msmarco/rg-NNNNN.parquet` | MS MARCO row groups, cached as they are range-read, so a download resumes. |
| `data/raw/msmarco/queries.parquet` | MS MARCO queries, shared by every `msmarco-<N>` collection. |
| `data/llm-cache.jsonl` | Cached LLM answers (query rewrites, judge labels). |
| `/data/hf-cache`, `/data/fastembed-cache` | Model caches in the Docker image (`HF_HOME`, `FASTEMBED_CACHE_PATH`). |

`semsearch info <name>` prints every manifest of a collection.

## Ingestion pipeline

Ingestion is three commands. `semsearch build <name>` runs them in order.

### 1. `download`

`datasets.download` writes `corpus.parquet` (`doc_id`, `title`, `text`,
`source`), `queries.parquet` (only queries that have qrels), `qrels.tsv` and
`dataset.json` (source, licence, counts). For `msmarco-<N>` only the parquet row
groups that hold the first N passages are fetched, through HTTP range reads,
and each row group is cached on disk. See [`datasets.md`](datasets.md).

### 2. `ingest`: prepare, then embed shards

**Prepare** streams `corpus.parquet` in batches and, per document:

1. normalises title and text (NFKC, control characters dropped, whitespace
   collapsed);
2. splits the text into windows of `SEMSEARCH_CHUNK_WORDS` words (default 256)
   that overlap by `SEMSEARCH_CHUNK_OVERLAP` words (default 32). A text that fits
   in one window is one chunk. The last window ends at the last word and keeps
   the full window size when it can, so there is no tiny tail. A document with
   no text becomes one chunk holding its title;
3. writes the chunks to fixed-size shards of `SEMSEARCH_SHARD_SIZE` chunks
   (default 16,384).

Prepare is skipped when `chunks.json` records the same chunk settings and every
shard exists. If the settings change after embedding has started, it stops and
asks for `--force` (re-chunk and re-embed).

**Embed** walks the chunk shards and embeds each one that has no embedding
shard yet:

1. The model sees `"<title>. <text>"` for each chunk (the title alone gives
   context to every chunk of a long document).
2. Vectors are L2-normalised and saved as float16 `.npy`: written to a
   temporary file, then renamed. `embeddings.json` is updated atomically after
   each shard. Killing the job loses at most the shard in progress, and running
   the same command again resumes.
3. Per shard, `embeddings.json` records model time (the embedding call alone)
   and wall time (read, embed, save). The ingest benchmark reads these numbers.
4. `--reuse-from <collections>` hard-links an embedding shard from another
   collection instead of computing it, when that collection embedded an
   identical chunk shard with the same model. `msmarco-1m` is a prefix of the
   larger MS MARCO collections, so their first shards are reused.
5. `--max-rate` caps chunks per second on a shared machine. `--limit-shards`
   stops after N new shards.

The embedding backend defaults to `auto`: sentence-transformers on the GPU
(Apple MPS or CUDA, fp16) when the `gpu` extra is installed, fastembed (ONNX on
the CPU) otherwise.

### 3. `index`

`semsearch index <name>` builds both indexes from the shards. Each build
deletes and replaces the previous index of that kind.

**BM25 (tantivy).** `title` and `text` are indexed with tantivy's English
stemmer (`en_stem`). `doc_id` and `source` are indexed whole (`raw`), and
`chunk_id` and `n_words` as integers, so filters become exact term and range
clauses. The writer uses a 256 MB heap and 2 threads.

**Vectors (LanceDB).** The `chunks` table is created by streaming the chunk and
embedding shards together, one shard at a time, so peak memory is one shard,
not the corpus. Each row holds the chunk's metadata and text, a `content_hash`
and the float32 vector. Then:

- a scalar index on `doc_id` (upserts and deletes look documents up by id);
- an ANN index with cosine distance, if the table has at least 5,000 rows.
  Below that, a flat exact scan is fast enough and k-means has too few points
  to train on, so the manifest records `index_type: FLAT`.

The default ANN index is `IVF_RQ` (RaBitQ binary codes) with
`num_partitions = √n`, queried with `nprobes = 80` and `refine_factor = 4`. It
won the index-type sweep on `msmarco-1m` (see `docs/decisions.md`). Other types:
`IVF_PQ` (`num_sub_vectors = dim / 8`), `IVF_HNSW_SQ`, `IVF_SQ`, `IVF_FLAT`
(`--index-type`, or `SEMSEARCH_INDEX_TYPE`).

Because the embeddings live in shards, the indexes can be rebuilt with other
settings at any time without embedding again.

## Query path

`SearchEngine.search(query, params)` runs these stages. Each stage runs inside
`Stages.stage(name)`, which records its wall time in the response's
`timings_ms`, observes the `semsearch_stage_seconds{stage=...}` histogram and
opens an OpenTelemetry span `semsearch.<stage>`.

**Depth.** Each retriever fetches `depth = max(offset + k, candidates)` chunks
(`candidates` defaults to 100). With rerank on, depth is at least
`rerank_depth`.

| Stage | What happens |
|---|---|
| `embed` | The query embedder (fastembed on the CPU by default, `SEMSEARCH_QUERY_EMBED_BACKEND`, with `SEMSEARCH_QUERY_THREADS` ONNX threads) embeds the query with the model's query prefix (for BGE English models, the BGE retrieval instruction). The model is the one recorded in `embeddings.json`. |
| `ann` | LanceDB cosine search for `depth` rows: probes `nprobes` IVF partitions, then re-scores `refine_factor × depth` candidates against the full float32 vectors. Filters go in as a SQL prefilter. Rows added after the ANN index was trained are scanned exactly. Score = cosine similarity. |
| `bm25` | The query is reduced to lower-case words (`\w+`), so user text is never parsed as tantivy query syntax. The words are matched leniently against `title` and `text`; filter clauses must match too. Returns the top `depth` chunks by BM25. |
| `fuse` | RRF over the two lists, keyed by `chunk_id`: `score = Σ 1 / (k + rank)` with `k = 60`. Ties keep the order in which hits were first seen. |
| `rerank` | Optional. The cross-encoder scores the top `rerank_depth` fused chunks (default 50) and they are re-sorted by that score. Chunks below `rerank_depth` are dropped: a reranked query pages through that one list, so a page never mixes cross-encoder order with fused order. |

**Modes.**

- `bm25`: the `bm25` stage only.
- `vector`: `embed`, then `ann`.
- `hybrid`: the BM25 search is submitted to the engine's thread pool, while
  `embed` and `ann` run on the request's own thread. Both results are then
  fused. The two retrievers run in parallel.

**After the stages.** With `group_by_doc`, only the best-ranked chunk of each
document is kept (the relevance benchmark ranks documents this way). The page
`[offset, offset + k)` is cut from the ranked list, and `timings_ms.total` is
the whole call.

Every hit carries `ranks` and `scores` from each stage that saw it, for example
`{"bm25": 3, "vector": 1, "rerank": 2}`. They show why a result ranks where it
does, and the search UI displays them.

## Sharded search

A corpus can be split by `doc_id` into N collections, the shards, and searched
through a router that fans each query out to all of them. A shard is either a
collection opened in the router's process or another `semsearch serve` reached
over HTTP. The router serves the same API as a single collection.

```mermaid
flowchart LR
    CL["Client"] --> RT["Router<br/>semsearch serve --shards"]
    RT -->|"retrieve (in-process)"| S0[("Shard 0<br/>local collection")]
    RT -->|"POST /api/retrieve"| S1[("Shard 1<br/>semsearch serve")]
    RT -->|"POST /api/retrieve"| S2[("Shard 2<br/>semsearch serve")]
    S0 --> MG["Merge each retriever's<br/>lists by score"]
    S1 --> MG
    S2 --> MG
    MG --> FU["RRF fusion"] --> RR["Rerank (optional)"] --> PG["Group, page"]
```

**Routing.** `shard_for(doc_id, N)` is a jump consistent hash of a 64-bit
blake2b digest of the `doc_id`. `--shard i/N` on `build`, `ingest` and `index`
splits a collection's corpus by it into `<name>-shard-<i>-of-<N>`, and the
router uses it to send each upsert and delete to the shard that owns the
document. Every document lives on exactly one shard.

**The query path on a router.**

| Stage | What happens |
|---|---|
| `fanout` | Every shard gets the query, its filters and `nprobes`, in parallel, and returns its BM25 and vector lists unfused (`SearchEngine.retrieve`), each `depth` deep, the depth one collection would fetch. The router waits for each shard up to that shard's timeout. |
| `merge` | Each retriever's lists from the shards that answered are merged by raw score (cosine similarity; BM25 score) and cut to `depth`, with ranks renumbered across shards. |
| `fuse` | RRF over the merged lists (hybrid mode), as for one collection. Hits are matched by `(shard, chunk_id)`, since chunk ids are numbered per shard. |
| `rerank` | Optional, once, in the router, over the top `rerank_depth` fused chunks. |

Grouping by document and paging then work as for one collection. Because the
vector list merged across shards is exactly one collection's list, vector
results match an unsplit collection. BM25 scores use each shard's own
statistics, which approach the global ones as shards grow.

**Failure handling.** A shard that does not answer in time is a `timeout`; one
that raises or answers with an error status is an `error`. If fewer than
`min_shards` shards answered (default: all), the search fails (HTTP 503).
Otherwise the result is built from the shards that answered and marked
`partial`. Every response lists each shard's status and timing. Each shard
call is counted in `semsearch_shard_requests_total` and traced as a
`semsearch.shard` span.

The decision and the alternatives are in [`decisions.md`](decisions.md); how
to run it is in [`operations.md`](operations.md#sharded-search).

## Filters are pushed down into both indexes

A filter (`source`, `doc_id`, `min_words`, `max_words`) is applied inside each
retriever, never after retrieval:

| Index | How the filter is applied |
|---|---|
| LanceDB | A SQL `where` clause with `prefilter=True`, e.g. `source IN ('a', 'b') AND n_words >= 50`. String values are quoted and escaped. |
| tantivy | Term-set queries on the raw `source` and `doc_id` fields and a range query on `n_words`, each wrapped in a constant-score query with score 0, all combined with the text query as `Must` clauses. BM25 scores are unchanged. |

A post-filter keeps only what survived from an unfiltered top k, so a selective
filter can return an empty page. With pushdown, each retriever returns its full
depth of matching chunks. `n_words` is the word count of the chunk, not of the
document.

## Update model

**The LanceDB table is the system of record once a collection is built.** It
holds the text, metadata, content hash and vector of every chunk. The tantivy
index is derived from it.

- **Upsert** (`semsearch upsert`, `POST /api/documents`). Each document is
  chunked with the current chunk settings, and each chunk gets
  `content_hash = blake2b(title, text, source)`. A document whose ordered chunk
  hashes equal the stored ones is skipped. For a changed document, chunks whose
  hash is already stored reuse the stored vector; only new content is embedded.
  The old chunks are deleted by `doc_id` and the new ones added with fresh
  `chunk_id`s (from `next_chunk_id` in `vector.json`), first in LanceDB, then in
  tantivy (delete by `doc_id` term, add, commit). Sending the same documents
  twice changes nothing the second time.
- **Delete** (`semsearch delete`, `POST /api/documents/delete`) removes every
  chunk of the given documents from both indexes.
- **Order and recovery.** Each write is atomic per index, LanceDB first. If the
  process dies between the two, `semsearch reindex <name> --bm25-only` rebuilds
  BM25 from the table.
- **Unindexed rows.** Rows added after the ANN index was trained are searched
  by an exact scan of that tail until `reindex` retrains the index.

**Schema version.** `collection.SCHEMA_VERSION` (currently `1`) names the layout
of the LanceDB columns and the tantivy schema. Both manifests record it, and
both indexes check it when they open. A mismatch raises `SchemaVersionError`
with the message `run semsearch reindex <name>`. `reindex`:

1. migrates the table (version 1 adds `content_hash` to tables that lack it;
   such rows re-embed on their next upsert);
2. rebuilds the BM25 index from the table's rows, so it matches after any
   updates;
3. retrains the ANN index over all rows (`--index-type` changes its type);
4. rebuilds the `doc_id` scalar index and compacts the table (`optimize`).

`semsearch index` is different: it rebuilds both indexes from the embedding
shards and drops every upsert and delete made since the build.

## Concurrency

| Mechanism | Where | Effect |
|---|---|---|
| Worker threads | `api.py` | tantivy, LanceDB and the models all block, so each search runs on an anyio worker thread, never on the event loop. |
| `search_workers` limiter | `api.py` | An `anyio.CapacityLimiter(search_workers)` (default 8) bounds searches running at once. Waiting for a slot counts against `request_timeout_s`; a request that waits too long gets a 504. A search that has started is not abandoned, so the bound holds. |
| ONNX threads per call | `config.py` | Each query embedding and each rerank call uses `SEMSEARCH_QUERY_THREADS` ONNX threads (default 1). Searches already run in parallel, so more threads per call would oversubscribe the CPU. |
| Engine thread pool | `search.py` | A `ThreadPoolExecutor(max_workers=2)` per engine runs the BM25 half of hybrid searches. It is shared by all searches in the process. Time spent queueing for it is not part of the `bm25` stage timing; it shows as `total` minus the stages. |
| uvicorn concurrency cap | `cli.py` (`serve`) | `limit_concurrency = max(64, 16 × search_workers)`. Beyond it uvicorn answers 503 to any request. |
| Single writer | `api.py` | An `anyio.Lock` lets one upsert or delete run at a time per process, on a worker thread. After the write, the engine refreshes both indexes, so the next search sees it. Searches keep running during a write and see the previous snapshot. |
| Rate limiter | `security.py` | A token bucket per client, guarded by a lock. Per process. |
| Shard fan-out pool | `router.py` | A router's `ThreadPoolExecutor` of `search_workers × shards` threads calls the shards in parallel. A call's timeout starts when it is queued; a timed-out call keeps its thread until it returns. |

Across processes there is no coordination. A process sees writes made by
another process only after it reopens the indexes (a restart). tantivy allows
one index writer at a time; a second writer fails to take the lock. Run one
writer per collection. See [`operations.md`](operations.md#scaling).

## Memory

The service is built to fit a large collection on one 16 GB machine shared
with other work.

| Data | Where it lives |
|---|---|
| Embedding shards | float16 on disk, half the size of float32. Memory-mapped when the vector index is built, and by the recall benchmark. Not used for serving. |
| Vector table | LanceDB's columnar files on disk: text, metadata and the full float32 vector of every chunk. |
| ANN index | IVF_RQ stores a RaBitQ code of about one bit per dimension per vector (IVF_PQ: `dim / 8` one-byte codes, 48 bytes for 384-d) plus the partition centroids. LanceDB keeps the index it reads in its in-process cache. |
| Re-scoring | `refine_factor` re-scores candidates against the full vectors read from disk, so full vectors never need to sit in RAM. |
| BM25 index | tantivy segments are memory-mapped; the OS page cache holds the hot parts. |
| Models | The query embedder and the cross-encoder, loaded once per process. `semsearch serve --no-rerank` skips the cross-encoder. |
| Ingestion | Peak memory is one shard at each step: prepare buffers one shard, embed holds one shard, the vector build streams one shard at a time. |

In Docker Compose the `api` service has a 4 GB memory limit
(`deploy.resources.limits.memory`). Each extra uvicorn worker or replica loads
its own models and index handles.
