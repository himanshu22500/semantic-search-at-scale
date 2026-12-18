# Operations runbook

How to deploy, configure, secure, scale, update, back up, monitor and debug the
search service. The design behind it is in [`architecture.md`](architecture.md).

## Contents

- [Deploy](#deploy)
- [Configuration](#configuration)
- [Endpoints](#endpoints)
- [Security](#security)
- [Scaling](#scaling)
- [Sharded search](#sharded-search)
- [Reindex and migrations](#reindex-and-migrations)
- [Incremental updates](#incremental-updates)
- [Resuming a killed ingestion job](#resuming-a-killed-ingestion-job)
- [Backups](#backups)
- [Monitoring](#monitoring)
- [Logs](#logs)
- [Troubleshooting](#troubleshooting)

## Deploy

Two ways: Docker (Compose), or bare metal with uv. Either way the indexes are
files in the data directory, opened by the API process. There is no database
server.

### Docker and Compose

The image (`Dockerfile`) is CPU-only: it has no torch, so embedding and the
cross-encoder run on fastembed (ONNX Runtime). It runs as the non-root user
`10001`, keeps all state on the `/data` volume, and starts `semsearch serve` by
default. Its `HEALTHCHECK` calls `/healthz`.

```bash
docker build -t semsearch:local .
```

`docker-compose.yml` defines four services on the `semsearch-data` volume:

| Service | Profile | What it does |
|---|---|---|
| `indexer` | `ingest` | `semsearch build ${SEMSEARCH_COLLECTION}`: download, ingest, index. |
| `api` | (none) | `semsearch serve` on port 8000. Read-only root file system, all capabilities dropped, `no-new-privileges`, 4 GB memory limit, healthcheck on `/readyz`. |
| `prometheus` | `observability` | Scrapes `api:8000/metrics` (`deploy/prometheus.yml`); UI on port 9090. |
| `jaeger` | `observability` | Receives OTLP/HTTP traces on the compose network; UI on port 16686. |

```bash
# 1. Build the indexes once (CPU embedding; SEMSEARCH_COLLECTION defaults to msmarco-100k)
docker compose --profile ingest run --rm indexer

# 2. Serve them on http://localhost:8000
docker compose up -d api

# 3. Optional: metrics and traces (Prometheus :9090, Jaeger UI :16686)
SEMSEARCH_TRACE_EXPORTER=otlp docker compose --profile observability up -d
```

Pick another collection with `SEMSEARCH_COLLECTION`, in the shell or in `.env`,
for both the indexer and the api:

```bash
SEMSEARCH_COLLECTION=scifact docker compose --profile ingest run --rm indexer
SEMSEARCH_COLLECTION=scifact docker compose up -d api
```

Settings come from `.env` (`env_file`, optional). The values under
`environment:` in the compose file win over it, because they describe the
container: `SEMSEARCH_DATA_DIR=/data`, the fastembed backends, the host and the
port.

Without Compose, the commands from the Dockerfile header:

```bash
docker run --rm -v semsearch-data:/data semsearch:local build scifact
docker run --rm -p 8000:8000 -v semsearch-data:/data \
    -e SEMSEARCH_COLLECTION=scifact semsearch:local
```

**Large collections: embed on the GPU host, serve from the container.**
Embedding in the container runs on the CPU. For a large collection, run
`semsearch ingest` and `semsearch index` on a host with the `gpu` extra, then
copy the collection directory into the volume. Compose names the volume
`semsearch_semsearch-data` (project `semsearch`):

```bash
docker run --rm --entrypoint sh \
    -v semsearch_semsearch-data:/data -v "$PWD/data/collections:/src:ro" \
    semsearch:local -c 'mkdir -p /data/collections && cp -R /src/msmarco-1m /data/collections/'
```

The copy runs as user `10001`, so the files belong to the service user, which
needs write access for upserts. Serving reads `lance/`, `bm25/` and the JSON
manifests; the chunk and embedding shards are only needed to rebuild the
indexes or run the recall benchmark.

The first start downloads the query embedder and the cross-encoder into
`/data/hf-cache` and `/data/fastembed-cache` on the volume; later starts reuse
them.

### Bare metal with uv

```bash
uv sync --frozen --no-dev --extra otel   # add --extra gpu on a GPU ingestion host
cp .env.example .env                     # then edit; every value shown is the default
uv run semsearch build scifact           # download + ingest + index
uv run semsearch serve --collection scifact
```

`semsearch serve` options: `--collection`, `--shards` (run as a router over a
shard map instead; see [Sharded search](#sharded-search)), `--host`, `--port`,
`--rerank/--no-rerank` (load the cross-encoder at start-up; default on) and
`--workers` (default 1). It binds `SEMSEARCH_HOST:SEMSEARCH_PORT`
(`127.0.0.1:8000` by default).

A minimal systemd unit:

```ini
[Unit]
Description=semsearch search API
After=network-online.target

[Service]
User=semsearch
WorkingDirectory=/srv/semsearch
EnvironmentFile=/srv/semsearch/.env
ExecStart=/srv/semsearch/.venv/bin/semsearch serve
Restart=on-failure
TimeoutStopSec=30

[Install]
WantedBy=multi-user.target
```

`EnvironmentFile=` puts every variable into the process environment, including
the ones that are not `SEMSEARCH_*` settings (`HF_HUB_OFFLINE`,
`FASTEMBED_CACHE_PATH`, `FORWARDED_ALLOW_IPS`, `OTEL_EXPORTER_OTLP_ENDPOINT`).

## Configuration

Every setting has a working default (`src/semsearch/config.py`), so an empty
`.env` works. [`.env.example`](../.env.example) lists them with comments.
Settings are read from the environment first, then from `.env` in the working
directory. Lists take `a,b,c` or a JSON list. Invalid values stop the process at
start-up with a validation error.

The settings that matter most in production:

| Setting | Default | Purpose |
|---|---|---|
| `SEMSEARCH_DATA_DIR` | `data` | Corpora, shards and indexes (`/data` in the image). |
| `SEMSEARCH_COLLECTION` | `msmarco-100k` | Collection that `semsearch serve` loads. |
| `SEMSEARCH_SHARDS` | empty | A shard map (TOML file, or comma-separated collections and URLs). Set, `semsearch serve` runs a router over the shards instead of serving `SEMSEARCH_COLLECTION`; `--collection` on the command line overrides it. |
| `SEMSEARCH_HOST`, `SEMSEARCH_PORT` | `127.0.0.1`, `8000` | Bind address. |
| `SEMSEARCH_API_KEYS` | empty | Keys allowed to call `/api`. Empty, with no admin keys either, means auth is off. |
| `SEMSEARCH_ADMIN_API_KEYS` | empty | Keys that may also upsert and delete. Empty means writes are disabled. |
| `SEMSEARCH_RATE_LIMIT_RPS`, `SEMSEARCH_RATE_LIMIT_BURST` | `50.0`, `100` | Token bucket per client; `0` turns it off. |
| `SEMSEARCH_CORS_ORIGINS` | empty | Allowed browser origins; empty means no CORS headers. |
| `SEMSEARCH_MAX_BODY_BYTES` | `1048576` | Largest request body. |
| `SEMSEARCH_REQUEST_TIMEOUT_S` | `10.0` | Per-search timeout, including the wait for a worker. |
| `SEMSEARCH_SEARCH_WORKERS` | `8` | Searches running at once (1-256). |
| `SEMSEARCH_SHUTDOWN_GRACE_S` | `10.0` | Seconds in-flight requests get on shutdown. |
| `SEMSEARCH_NPROBES`, `SEMSEARCH_REFINE_FACTOR` | `80`, `4` | ANN recall/latency trade-off. |
| `SEMSEARCH_CANDIDATES` | `100` | Chunks per retriever before fusion (1-2000). |
| `SEMSEARCH_RRF_K` | `60` | RRF constant. |
| `SEMSEARCH_RERANK_DEPTH` | `50` | Fused chunks the cross-encoder rescores (1-500). |
| `SEMSEARCH_QUERY_EMBED_BACKEND` | `fastembed` | Backend for query embedding in `serve`, `search`, `upsert` and the benchmarks. |
| `SEMSEARCH_QUERY_THREADS` | `1` | ONNX threads per query embedding and per rerank call (0-64; `0` lets the runtime decide). |
| `SEMSEARCH_EMBED_THREADS` | `4` | ONNX threads for fastembed during ingestion; `0` lets the runtime decide. |
| `SEMSEARCH_RERANK_MODEL`, `SEMSEARCH_RERANK_BACKEND` | `cross-encoder/ms-marco-MiniLM-L-6-v2`, `auto` | The cross-encoder; `auto` = GPU with the `gpu` extra, else ONNX on the CPU. |
| `SEMSEARCH_INDEX_TYPE` | `IVF_RQ` | ANN index type used by `semsearch index`. |
| `SEMSEARCH_CHUNK_WORDS`, `SEMSEARCH_CHUNK_OVERLAP` | `256`, `32` | Chunking, for ingestion and for upserts. |
| `SEMSEARCH_LOG_LEVEL`, `SEMSEARCH_LOG_JSON` | `info`, `true` | Logging. |
| `SEMSEARCH_TRACE_EXPORTER` | `none` | `none`, `console` or `otlp`. |

Standard variables the service also reads: `OTEL_EXPORTER_OTLP_ENDPOINT`
(traces), `HF_HOME`, `HF_HUB_OFFLINE` and `FASTEMBED_CACHE_PATH` (models),
`FORWARDED_ALLOW_IPS` (uvicorn, see below).

## Endpoints

| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /api/search`, `POST /api/search` | API key | One search. Same fields as a query string or a JSON body. |
| `POST /api/retrieve` | API key | Each retriever's ranked chunks, unfused: what a shard returns to a router. Not served by a router. |
| `GET /api/collection` | API key | The served collection's manifests (`semsearch info`). |
| `POST /api/documents` | admin key | Upsert up to 1,000 documents: `{"documents": [{"doc_id", "text", "title", "source"}]}`. |
| `POST /api/documents/delete` | admin key | Delete up to 1,000 documents: `{"doc_ids": [...]}`. |
| `GET /healthz` | none | Liveness. |
| `GET /readyz` | none | Readiness: 200 with the collection name once the engine is loaded. |
| `GET /metrics` | none | Prometheus metrics. |
| `GET /` | none | The search UI. |

Search fields: `q` (1-512 characters), `mode` (`bm25`, `vector`, `hybrid`),
`k` (1-100), `offset` (0-1000), `rerank`, `source` and `doc_id` (comma-separated
or repeated, up to 100 values), `min_words`, `max_words`, `group_by_doc`, and
two per-request overrides of the server settings: `candidates` (10-1000) and
`nprobes` (1-1000). Unknown fields are rejected with 422. A response carries
`hits`, `timings_ms`, and `next_offset` (null on the last page). With
`rerank=true`, a query pages through the top `SEMSEARCH_RERANK_DEPTH` fused
chunks in cross-encoder order, and no further.

`POST /api/retrieve` takes `q`, `mode`, `depth` (1-2000 chunks per retriever),
the same filters and `nprobes`, and returns `lists` (`{"bm25": [...],
"vector": [...]}`, each ranked by its retriever's raw score) and
`timings_ms`. A router calls it on every remote shard.

On a router (`semsearch serve --shards`) the endpoints are the same, without
`/api/retrieve`. A search response also has `partial` (true when some shards
did not answer) and `shards`: for every shard, its `name`, `status` (`ok`,
`timeout` or `error`), `ms` from the router's call to the answer, its own
`timings_ms` when it answered and the `error` when it did not. Each hit names
its `shard`; `chunk_id` is numbered per shard. `GET /api/collection` lists the
shards. Document writes go to the shards that own the documents, and the
response adds each shard's counts under `shards`.

FastAPI also serves its default `/docs`, `/redoc` and `/openapi.json`, without
auth.

## Security

### API keys and admin keys

- `SEMSEARCH_API_KEYS`: comma-separated keys for `/api`. Clients send one in
  `X-API-Key: <key>` or `Authorization: Bearer <key>`. A missing or wrong key
  gets 401.
- `SEMSEARCH_ADMIN_API_KEYS`: keys that may also call the document endpoints.
  An admin key is accepted everywhere an API key is.
- With no keys at all, auth is off and the start-up log warns that `/api` is
  open. Setting only admin keys turns auth on, so every `/api` call then needs
  an admin key. Set both lists.
- With no admin keys, the write endpoints answer 403 to everyone, even with
  auth off.
- Keys are compared in constant time against every configured key. The caller
  is identified by a SHA-256 fingerprint of the key, never the key itself.
- Keys are read at start-up. To rotate: add the new key, restart, move clients,
  remove the old key, restart.
- Never commit real keys. `.env` is gitignored and kept out of the image.

`/healthz`, `/readyz`, `/metrics`, `/` and the FastAPI docs need no key. Keep
`/metrics` and the docs off the public internet at the proxy or the network.

### Rate limits

A token bucket per client: per API key when auth is on, per client IP when it
is off. `SEMSEARCH_RATE_LIMIT_RPS` tokens are added per second, up to
`SEMSEARCH_RATE_LIMIT_BURST`. An empty bucket gets 429 with a `Retry-After`
header, and `semsearch_rate_limited_total` goes up. It covers every `/api`
route. Idle buckets are dropped, and at most 10,000 clients are tracked, least
recently seen first out.

The limiter lives in the process. With several workers or replicas, each
enforces the limit on its own. For one global limit, rate-limit in the reverse
proxy.

### CORS

`SEMSEARCH_CORS_ORIGINS` lists the browser origins allowed to call the API from
other sites. Empty (the default) adds no CORS headers, so only same-origin pages
(the built-in search UI) can call it from a browser. When set: methods `GET` and
`POST`; request headers `Authorization`, `Content-Type`, `X-API-Key`,
`X-Request-ID`; exposed headers `Retry-After` and `X-Request-ID`.

### Request limits

| Limit | Value | Response |
|---|---|---|
| Body size | `SEMSEARCH_MAX_BODY_BYTES`, checked from `Content-Length` and while reading chunked bodies | 413 |
| Query and filter sizes | see [Endpoints](#endpoints) | 422 |
| Documents per write | 1,000 | 422 |
| Search time | `SEMSEARCH_REQUEST_TIMEOUT_S`, including the wait for one of `SEMSEARCH_SEARCH_WORKERS` slots | 504 |
| Open requests | `max(64, 16 × search_workers)` (uvicorn `limit_concurrency`) | 503 |

The search UI is served with a Content-Security-Policy that allows only its own
inline script and style (by hash) and requests to the same origin, plus
`X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`.

### Behind a TLS-terminating reverse proxy

The service speaks plain HTTP. Terminate TLS in a reverse proxy (nginx, Caddy,
Traefik, a cloud load balancer) and keep the service port private.

Pass the real client address. With auth off, the rate limit is per client IP;
without forwarded addresses every client shares the proxy's bucket. uvicorn
trusts `X-Forwarded-For` and `X-Forwarded-Proto` only from addresses in
`--forwarded-allow-ips`, which defaults to the `FORWARDED_ALLOW_IPS` environment
variable, else `127.0.0.1,::1`.

- **With `semsearch serve`:** proxy headers are on (uvicorn's default). If the
  proxy is not on the same host, set `FORWARDED_ALLOW_IPS` to its address. In
  Docker that is the address the container sees the proxy connect from. Compose
  passes `.env` into the container, so `FORWARDED_ALLOW_IPS` can go there.
- **Running uvicorn directly**, with the same limits `semsearch serve` sets:

  ```bash
  SEMSEARCH_COLLECTION=msmarco-1m uv run uvicorn semsearch.api:create_app --factory \
      --host 127.0.0.1 --port 8000 \
      --proxy-headers --forwarded-allow-ips 10.0.0.5 \
      --no-access-log --log-level warning \
      --timeout-graceful-shutdown 10 --limit-concurrency 128
  ```

  The app reads the collection from `SEMSEARCH_COLLECTION` and loads the
  cross-encoder unless `SEMSEARCH_SERVE_RERANK=0`. `128` is
  `max(64, 16 × search_workers)` at the default of 8 workers.

An nginx location:

```nginx
location / {
    proxy_pass http://127.0.0.1:8000;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Request-ID $request_id;
}
```

The service keeps a client's `X-Request-ID` when it matches
`[A-Za-z0-9._:-]{1,128}`, otherwise it makes one, and returns it on every
response.

## Scaling

Measure before and after each change: `semsearch bench load` for throughput and
latency, `semsearch bench recall` for the recall cost of the ANN settings. See
[`benchmarks.md`](benchmarks.md).

### Vertical first

| Knob | Effect |
|---|---|
| `SEMSEARCH_SEARCH_WORKERS` | Searches running at once. Raise it while CPU has headroom and p95 holds; past CPU saturation it only adds queueing. |
| `SEMSEARCH_NPROBES` | IVF partitions probed per query. Higher finds more true neighbours and costs more. Callers can override it per request (`nprobes`). |
| `SEMSEARCH_REFINE_FACTOR` | Candidates re-scored with the full vectors, as a multiple of the depth. Higher recovers recall lost to PQ and reads more from disk. `0` turns it off. |
| `SEMSEARCH_CANDIDATES` | Retrieval depth before fusion. Deeper lists help fusion and rerank and cost both retrievers time. Per-request override: `candidates`. |
| `SEMSEARCH_RERANK_DEPTH` | The cross-encoder costs one model pass per chunk; keep it as low as relevance allows. It also caps how far a reranked query can page. |
| `SEMSEARCH_QUERY_THREADS` | ONNX threads per query embedding and rerank call. Searches already run in parallel, so at high concurrency more threads per call oversubscribe the CPU; at low concurrency more threads can cut single-query latency. |
| ANN index type | `semsearch reindex <name> --index-type IVF_HNSW_SQ` (or another type) swaps the index in place. |

Pick `nprobes` and `refine_factor` from the frontier table of the recall
benchmark, not by guessing.

### Horizontal: read replicas with one writer

Run several API processes over the same collection directory behind a load
balancer:

- **One writer.** Only one instance gets `SEMSEARCH_ADMIN_API_KEYS`; on the
  others the write endpoints answer 403. Or make no API writes at all and
  update offline with the CLI.
- **The volume is shared, but mounted read-write.** The replicas never write
  to it, but tantivy takes a file lock (`.tantivy-meta.lock`) when it opens the
  index and fails with `Failed to acquire Lockfile ... Permission denied` on a
  read-only mount (tantivy 0.27).
- **Replicas see writes only after a restart.** A process refreshes its indexes
  after its own writes only. After a batch of writes on the writer, restart the
  replicas one at a time. To give each replica its own disk instead, copy the
  collection directory to it while no writes run, then restart it.
- **Rate limits are per process.** N replicas allow N times the configured
  rate. Put a global limit in the proxy.
- **Each replica loads its own models and index handles.** Size memory per
  process.

`semsearch serve --workers N` runs N uvicorn worker processes on one port, with
the same per-process caveats: N copies of the models, N rate limiters, writes
through one worker unseen by the others until restart, and writes in different
workers not serialised by the per-process write lock. Keep `--workers 1` on the
writer.

**Prometheus with several workers.** `/metrics` serves the default in-process
registry, so with `--workers N` each scrape reaches one worker and shows only
its counters. Prometheus' multiprocess mode (`PROMETHEUS_MULTIPROC_DIR` and a
`MultiProcessCollector` registry) would be needed to merge them, and `api.py`
does not set it up. Run one worker per process or container, scale with
replicas, and scrape each replica as its own target.

### Sharding

When one collection outgrows one machine, or one process, split it into
shards: see [Sharded search](#sharded-search). Read replicas (above) add
query capacity over the same data; shards split the data itself.

## Sharded search

A sharded corpus is N ordinary collections, each holding the documents whose
`doc_id` hashes to it, and a router that sends every query to all of them and
merges the answers into one ranking. Why the merge works the way it does is in
[`decisions.md`](decisions.md).

### 1. Build the shards

Each shard is built from the full corpus by `--shard i/N` (0-based) on
`build`, `ingest` or `index`, on whichever machine will serve it:

```bash
uv run semsearch build msmarco-1m --shard 0/4    # collection msmarco-1m-shard-0-of-4
uv run semsearch build msmarco-1m --shard 1/4    # here, or on another machine
uv run semsearch build msmarco-1m --shard 2/4
uv run semsearch build msmarco-1m --shard 3/4
```

The split streams `corpus.parquet` of the source collection, keeps the
documents of shard `i`, and writes them to `<name>-shard-<i>-of-<N>/`, with a
`shard.json` that records the source, `i`, `N` and the routing function. It is
skipped when done already (`ingest --force` redoes it). An empty `source`
field becomes the source collection's name, as it would without sharding.
`semsearch info <shard>` shows `shard.json`.

A document's shard depends on N. Changing N moves documents between shards,
and there is no resharding tool: build the new shards from the corpus and
switch the router over.

### 2. Write a shard map

A TOML file listing the shards in order, shard 0 first:

```toml
name = "msmarco-1m"       # the collection name in responses; default: the file name
min_shards = 3            # shards that must answer a search; default: all of them
timeout_s = 2.0           # per-shard search timeout, seconds (default 2.0)
write_timeout_s = 60.0    # per-shard upsert/delete timeout, seconds (default 60.0)

[[shards]]                # shard 0: a collection opened in the router's process
collection = "msmarco-1m-shard-0-of-4"

[[shards]]                # shard 1: another `semsearch serve`
name = "shard-1"          # default: the collection name, or shard-<position>
url = "http://10.0.0.11:8000"
api_key_env = "SEMSEARCH_SHARD1_KEY"   # the variable that holds its API key
timeout_s = 1.5           # overrides the default above

# ... shards 2 and 3
```

Keys never go in the file: `api_key_env` names an environment variable of the
router process. Unknown fields are errors. A local shard built with `--shard`
must sit at its own position; the router refuses to start otherwise.

For a quick check, `--shards` and `SEMSEARCH_SHARDS` also take an inline list
of collections and URLs, with the defaults above and no keys:
`--shards msmarco-1m-shard-0-of-2,http://10.0.0.11:8000`.

### 3. Serve

Each remote shard is a plain `semsearch serve --collection <shard>`. The router
is `semsearch serve --shards <map>` (or `SEMSEARCH_SHARDS`):

```bash
# on 10.0.0.11: only the router calls it
SEMSEARCH_API_KEYS=<router key> SEMSEARCH_RATE_LIMIT_RPS=0 SEMSEARCH_HOST=0.0.0.0 \
    uv run semsearch serve --collection msmarco-1m-shard-1-of-4 --no-rerank

# the router
SEMSEARCH_SHARD1_KEY=<router key> uv run semsearch serve --shards shards.toml
```

From the terminal, `semsearch search --shards shards.toml "query"` runs the
same router in-process, once.

- **The query path.** The router asks every shard, in parallel, for its BM25
  and vector lists (`POST /api/retrieve`, or in-process for a local shard),
  each `max(offset + k, candidates)` deep (at least `rerank_depth` with
  rerank), with the request's filters and `nprobes`. It merges each list
  across shards by raw score, fuses with RRF, reranks once and pages. The
  shards need no reranker; the router loads it. Local shards share one query
  embedder.
- **Timeouts.** Each shard gets its own `timeout_s`, counted from the moment
  the router sends the query. Keep the shard timeouts well under the router's
  `SEMSEARCH_REQUEST_TIMEOUT_S`, which bounds the whole request. A local shard
  that times out keeps its thread until its search returns.
- **Partial results.** If at least `min_shards` shards answer, the response
  carries what they returned, with `"partial": true` when any shard is
  missing. With fewer, the request fails with 503 and a `detail` that lists
  every shard's status. Callers that cannot use partial results should check
  `partial`; leaving `min_shards` unset makes every shard required.
- **Writes.** `POST /api/documents` and `/api/documents/delete` on the router
  (and `semsearch upsert --shards`, `semsearch delete --shards`) send each
  document to the shard that owns its `doc_id`, writing the shards in
  parallel. The router's key for a remote shard must be an admin key there.
  If a shard fails, the router answers 502 with every shard's status; the
  other shards have applied their part. Writes are idempotent, so retry the
  whole request.
- **Auth and limits.** The router authenticates and rate-limits clients.
  Shards see one client, the router: turn their rate limiter off
  (`SEMSEARCH_RATE_LIMIT_RPS=0`) and keep them reachable from the router only.
- **Readiness.** The router's `/readyz` answers once its own process is up
  (`"shards": N`); it does not probe remote shards. A shard that is down shows
  in every response's `shards` report and in `semsearch_shard_requests_total`.
- **Workers.** The router has a thread pool of `SEMSEARCH_SEARCH_WORKERS`
  times the number of shards, so every concurrent search can reach every shard
  at once.

## Reindex and migrations

```bash
uv run semsearch reindex <name>                       # migrate + rebuild BM25 + retrain ANN + compact
uv run semsearch reindex <name> --bm25-only           # only rebuild the BM25 index from the table
uv run semsearch reindex <name> --index-type IVF_RQ   # also switch the ANN index type
```

Run it when:

- opening a collection fails after an upgrade that bumped `SCHEMA_VERSION`:

  ```text
  SchemaVersionError: <name>: vector index has schema version <found>, this build needs <current>; run `semsearch reindex <name>`
  ```

  (or the same for the `bm25` index);
- many documents were upserted: rows added since the ANN index was trained are
  scanned exactly until `reindex` folds them in, and updates leave small table
  fragments that it compacts;
- a write died between LanceDB and tantivy (`--bm25-only`);
- after restoring an older LanceDB version (`--bm25-only`, see [Backups](#backups)).

`reindex` deletes and rebuilds `bm25/` and replaces the ANN index. Stop the API
first, or run it on a copy of the collection directory and swap the copy in.
It prints a JSON report (`migrated`, timings, `rows`, `schema_version`).

**`reindex` vs `index`.** `reindex` rebuilds from the LanceDB table and keeps
every upsert and delete. `semsearch index` (and `semsearch build`, which always
runs it) rebuilds both indexes from the embedding shards and drops them. Do not
run `index` or `build` on a collection that has taken updates unless you mean to
discard them.

A schema version of `None` in the error means the manifest is missing: the
collection was never indexed, or `SEMSEARCH_DATA_DIR` points at the wrong
place. Run `semsearch index <name>` (or `build`), not `reindex`.

## Incremental updates

Documents have a `doc_id`, `text`, and optionally `title` and `source` (default:
the collection name). An upsert replaces every chunk of a changed document and
skips unchanged ones; see [the update model](architecture.md#update-model).

**CLI:**

```bash
# docs.jsonl: one {"doc_id": ..., "text": ..., "title": ..., "source": ...} per line
uv run semsearch upsert <name> docs.jsonl --batch 1000
uv run semsearch delete <name> doc-17 doc-42
uv run semsearch delete <name> --from-file ids.txt     # one doc id per line
```

`upsert` prints totals: `upserted`, `unchanged`, `chunks_added`,
`chunks_deleted`, `chunks_embedded`, `seconds`. `delete` prints `deleted_docs`,
`missing_docs`, `chunks_deleted`, `seconds`. The CLI embeds with the query
embedder (`SEMSEARCH_QUERY_EMBED_BACKEND`, fastembed by default) and the model
the collection was built with.

**API (admin key):**

```bash
curl -s -X POST http://localhost:8000/api/documents \
    -H "X-API-Key: $ADMIN_KEY" -H "Content-Type: application/json" \
    -d '{"documents": [{"doc_id": "doc-17", "title": "Espresso", "text": "..."}]}'

curl -s -X POST http://localhost:8000/api/documents/delete \
    -H "X-API-Key: $ADMIN_KEY" -H "Content-Type: application/json" \
    -d '{"doc_ids": ["doc-42"]}'
```

The serving process applies one write at a time, refreshes its indexes, and
updates `semsearch_index_rows`. The next search sees the change.

Rules:

- Write through the API while the API runs, and through the CLI while it is
  stopped. A running API does not see CLI writes until it restarts, and a CLI
  write during an API write fails on tantivy's writer lock.
- Keep `SEMSEARCH_CHUNK_WORDS` and `SEMSEARCH_CHUNK_OVERLAP` equal to the values
  the collection was built with (`chunks.json` → `params`). Upserts chunk with
  the current settings.
- A request body is capped by `SEMSEARCH_MAX_BODY_BYTES` and 1,000 documents.
  Bulk loads go through the CLI.
- Run `semsearch reindex <name>` after large batches.

## Resuming a killed ingestion job

Run the same command again:

```bash
uv run semsearch ingest msmarco-1m        # or: uv run semsearch build msmarco-1m
```

- **Download.** MS MARCO row groups are cached in `data/raw/msmarco/` as they
  arrive, so `download` resumes where it stopped. BEIR files are small and are
  fetched again.
- **Prepare** is skipped when the chunk settings are unchanged.
- **Embed** continues from `embeddings.json`. At most the shard in progress is
  lost.
- **Index** needs complete embeddings (`complete: true` in `embeddings.json`) and
  rebuilds from scratch.

Progress: `uv run semsearch info <name>` shows `embeddings.shards_done` and
`complete`. Changing the model or the chunk settings mid-way stops with an error
that asks for `--force`, which starts over.

On a shared machine, `--max-rate <chunks/s>` throttles embedding,
`--limit-shards N` stops after N new shards (run it in pieces), and `nice -n 10`
lowers the CPU priority.

## Backups

**What to back up.** The collection directory `data/collections/<name>/` holds
all of a collection's state.

| Part | Needed for |
|---|---|
| `lance/` | The system of record after updates. Back it up. |
| `vector.json`, `bm25.json`, `embeddings.json`, `chunks.json`, `dataset.json` | Schema version, `next_chunk_id`, the model name, provenance. Back them up. |
| `bm25/` | Derived. `semsearch reindex <name> --bm25-only` rebuilds it from `lance/`. |
| `chunks/`, `emb/` | Rebuilding the indexes without re-embedding. They hold the corpus as built, not later updates. |
| `data/llm-cache.jsonl` | LLM answers already paid for. |

**How.** Stop writes (stop the API, or restart it without admin keys), copy the
directory, then resume. Embedding shards reused with `--reuse-from` are hard
links; `rsync -aH` keeps them as links.

```bash
rsync -aH data/collections/msmarco-1m/ /backups/msmarco-1m-$(date +%F)/

# from the Compose volume
docker run --rm -v semsearch_semsearch-data:/data:ro -v "$PWD:/backup" \
    alpine tar czf /backup/semsearch-data.tgz -C /data collections
```

**LanceDB versions.** Every write to the table creates a new table version, so
a bad batch of upserts can be rolled back without a backup:

```python
import lancedb

table = lancedb.connect("data/collections/msmarco-1m/lance").open_table("chunks")
print(table.list_versions())
table.restore(42)  # the last good version; written as a new version
```

Then run `semsearch reindex msmarco-1m --bm25-only` so BM25 matches, and
restart the API. `reindex` compacts the table with LanceDB's `optimize()`,
which by default removes versions older than 7 days; keep file backups for
anything older.

## Monitoring

### Metrics

`GET /metrics` (Prometheus text format):

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `semsearch_http_requests_total` | counter | `route`, `method`, `status` | Requests, labelled by route template (`/api/search`), never the raw path; unmatched routes are `other`. |
| `semsearch_http_request_seconds` | histogram | `route`, `method` | Request latency. |
| `semsearch_stage_seconds` | histogram | `stage` | Time per query stage: `embed`, `ann`, `bm25`, `fuse`, `rerank`; on a router also `fanout` (waiting for the shards) and `merge`. |
| `semsearch_searches_total` | counter | `mode`, `rerank` | Searches by mode. |
| `semsearch_rate_limited_total` | counter | | Requests refused with 429. |
| `semsearch_index_rows` | gauge | `index` (`bm25`, `vector`) | Rows in each index of the served collection; set at start-up and after each write. Not set by a router. |
| `semsearch_shard_requests_total` | counter | `shard`, `op` (`search`, `upsert`, `delete`), `status` (`ok`, `timeout`, `error`) | A router's calls to each shard. |
| `semsearch_shard_request_seconds` | histogram | `shard`, `op` | Time from a router's call to the shard's answer, or to the timeout. |
| `semsearch_sharded_searches_total` | counter | `outcome` (`complete`, `partial`, `failed`) | A router's searches: every shard answered, enough did, or too few did (503). |

The Prometheus client's default collectors are exported too (for example
`process_resident_memory_bytes` on Linux).

### Suggested alerts

Replace `<...>` with your own targets.

```yaml
groups:
  - name: semsearch
    rules:
      - alert: SemsearchDown
        expr: up{job="semsearch"} == 0
        for: 2m
      - alert: SemsearchServerErrors
        expr: |
          sum(rate(semsearch_http_requests_total{route="/api/search",status=~"5.."}[5m]))
            / sum(rate(semsearch_http_requests_total{route="/api/search"}[5m])) > <error ratio>
        for: 10m
      - alert: SemsearchTimeouts           # 504: the search worker pool is saturated
        expr: sum(rate(semsearch_http_requests_total{status="504"}[5m])) > 0
        for: 10m
      - alert: SemsearchSlowSearches
        expr: |
          histogram_quantile(0.95,
            sum by (le) (rate(semsearch_http_request_seconds_bucket{route="/api/search"}[5m]))) > <p95 SLO in seconds>
        for: 10m
      - alert: SemsearchRateLimiting
        expr: rate(semsearch_rate_limited_total[5m]) > <expected rate>
        for: 15m
      - alert: SemsearchIndexesDiffer      # BM25 and vector row counts should match
        expr: semsearch_index_rows{index="bm25"} != ignoring(index) semsearch_index_rows{index="vector"}
        for: 15m
      - alert: SemsearchShardFailing       # router: a shard times out or fails
        expr: sum by (shard) (rate(semsearch_shard_requests_total{op="search",status!="ok"}[5m])) > 0
        for: 10m
      - alert: SemsearchPartialResults     # router: searches missing shards, or refused
        expr: sum(rate(semsearch_sharded_searches_total{outcome!="complete"}[5m])) > 0
        for: 10m
```

On a router, `histogram_quantile(0.95, sum by (le, shard)
(rate(semsearch_shard_request_seconds_bucket{op="search"}[5m])))` shows which
shard is slow.

When `SemsearchSlowSearches` fires, break the latency down by stage:
`histogram_quantile(0.95, sum by (le, stage) (rate(semsearch_stage_seconds_bucket[5m])))`.

### Tracing with Jaeger

Set `SEMSEARCH_TRACE_EXPORTER=otlp` (needs the `otel` extra, which the image
has) and point `OTEL_EXPORTER_OTLP_ENDPOINT` at an OTLP/HTTP collector.

- **Compose:** `SEMSEARCH_TRACE_EXPORTER=otlp docker compose --profile observability up -d`.
  The api sends to `http://jaeger:4318`; open the Jaeger UI on
  `http://localhost:16686` and pick the service `semsearch`.
- **Bare metal:**

  ```bash
  docker run -d --name jaeger -e COLLECTOR_OTLP_ENABLED=true \
      -p 16686:16686 -p 4318:4318 jaegertracing/all-in-one:1.76.0
  SEMSEARCH_TRACE_EXPORTER=otlp OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 \
      uv run semsearch serve
  ```

Each request is a server span named `<METHOD> <route>` with
`http.request.method`, `http.route`, `http.response.status_code` and
`semsearch.request_id`. The query stages nest under it as `semsearch.embed`,
`semsearch.ann`, `semsearch.bm25`, `semsearch.fuse` and `semsearch.rerank`,
including the BM25 span that runs on another thread. `SEMSEARCH_TRACE_EXPORTER=console`
prints spans to stdout instead. With `none` (the default), tracing costs
nothing.

On a router, `semsearch.fanout` holds one `semsearch.shard` span per shard
call, with `semsearch.shard`, `semsearch.shard.kind` (`local`, `remote`),
`semsearch.shard.op` and `semsearch.shard.status`; it ends when the answer
arrives or the router stops waiting, and is marked as an error on a timeout or
a failure. A local shard's stages nest under its span. A remote shard receives
the trace context in a W3C `traceparent` header: any request that carries one
makes the server span a child of the caller's, so the shard's spans join the
router's trace when both export to the same collector. Then come
`semsearch.merge`, `semsearch.fuse` and `semsearch.rerank`.

## Logs

Logs go to stderr, one JSON object per line (`SEMSEARCH_LOG_JSON=false` for
plain text). Every line has `ts`, `level`, `logger` and `msg`, plus `trace_id`
when a span is active, so a log line leads to its trace.

| Logger | What |
|---|---|
| `semsearch.access` | One line per request: `method`, `route`, `path`, `status`, `duration_ms`, `client`, `request_id`. Unhandled errors with `exc`. `/healthz`, `/readyz` and `/metrics` are logged at `debug`. |
| `semsearch.api` | Start-up (`ready`, with `collection` and `rerank`) and the warning when auth is off. |

```text
{"ts": "2026-12-06T18:02:11.204000+00:00", "level": "info", "logger": "semsearch.access",
 "msg": "GET /api/search 200", "method": "GET", "route": "/api/search", "path": "/api/search",
 "status": 200, "duration_ms": <ms>, "client": "10.0.0.7", "request_id": "<id>", "trace_id": "<id>"}
```

uvicorn's own access log is off and its log level is `warning`.

## Troubleshooting

### Readiness fails or `/readyz` returns 503

- **Connection refused for a while after start.** uvicorn opens the port only
  after the app has loaded the indexes, the query embedder and the
  cross-encoder. The first start also downloads the models. The Docker
  healthcheck allows a start period (120 s in the Dockerfile, 180 s in Compose).
  Wait for the `ready` log line. `--no-rerank` skips the cross-encoder.
- **The process exits at start-up** ("Application startup failed"). Read the
  log: a `SchemaVersionError` (below), a model download that failed offline
  (below), or an invalid setting.
- **503 with the plain-text body `Service Unavailable`.** uvicorn's open-request
  cap (`max(64, 16 × search_workers)`) is full, and health checks are refused
  along with everything else. The instance is overloaded, not broken. Add
  capacity, lower the load, or shed at the proxy.
- **503 with `{"status": "unavailable"}`.** The app is shutting down, or its
  engine is not loaded.

### `SchemaVersionError`

```text
SchemaVersionError: <name>: bm25 index has schema version <found>, this build needs <current>; run `semsearch reindex <name>`
```

The index was built by a version with another layout. Stop the API, run
`semsearch reindex <name>`, start it again. If the version is `None`, the
manifest is missing: build the collection with `semsearch index <name>`, or fix
`SEMSEARCH_DATA_DIR` / `SEMSEARCH_COLLECTION`.

### Out of memory during indexing

Find the step first (the CLI prints one line per finished step):

- **Embedding.** Lower `--batch-size` (or `SEMSEARCH_EMBED_BATCH_SIZE`). On
  Apple GPUs the batch shares unified memory with everything else.
- **Index build.** Build one index at a time: `semsearch index <name> --no-vector`,
  then `--no-bm25`. The vector build streams one shard at a time; the ANN
  training step runs inside LanceDB. Close other heavy work.
- **Docker.** The indexer has no memory limit in Compose, but Docker Desktop's
  VM does; raise it, or build on the host and copy the collection in.
- `SEMSEARCH_SHARD_SIZE` sets the streaming unit, but it is fixed once a
  collection is chunked (changing it needs `--force`).

### Slow queries: which stage?

Every response has `timings_ms`, e.g.
`{"embed": ..., "ann": ..., "bm25": ..., "fuse": ..., "rerank": ..., "total": ...}`.
`semsearch search <name> "<query>"` prints the same breakdown, and Jaeger shows
the same stages as spans.

| Slow part | Likely cause and fix |
|---|---|
| `embed` | CPU contention: compare `SEMSEARCH_QUERY_THREADS × SEMSEARCH_SEARCH_WORKERS` with the cores free for the service. |
| `ann` | `nprobes` or `refine_factor` too high; many rows added since the ANN index was trained (run `reindex`); no ANN index (collections under 5,000 rows are scanned exactly); cold page cache right after a restart. |
| `bm25` | Very common query terms over a large index; a large `candidates`. |
| `rerank` | `SEMSEARCH_RERANK_DEPTH`: the cross-encoder scores that many chunks per reranked search; also CPU contention, as for `embed`. |
| `total` larger than the slowest path (`embed` + `ann`, or `bm25`) plus `fuse` and `rerank` | The hybrid BM25 lookup queued for the engine's two-thread pool, which all searches in the process share. |
| Client latency much larger than `total` | Waiting for a worker slot, the network, or the proxy. |

### 429 Too Many Requests

The client's token bucket is empty; `Retry-After` says when to try again.

- With auth off behind a proxy that doesn't pass client addresses, every client
  shares one bucket. Fix `FORWARDED_ALLOW_IPS` ([above](#behind-a-tls-terminating-reverse-proxy)).
- With auth on, all clients that share a key share a bucket. Give them their own
  keys, or raise `SEMSEARCH_RATE_LIMIT_RPS` / `SEMSEARCH_RATE_LIMIT_BURST`.
- For load tests, start the server with `SEMSEARCH_RATE_LIMIT_RPS=0`.

### Model download fails offline

Models come from the Hugging Face Hub on first use: the query embedder and the
cross-encoder through fastembed, and on GPU hosts the sentence-transformers
models.

1. Keep the caches on persistent storage. fastembed's default cache is under
   the system temp directory, which may be wiped: set `FASTEMBED_CACHE_PATH`.
   sentence-transformers uses `HF_HOME`. The image sets both under `/data`.
2. Warm the caches once with network access: start `semsearch serve` once, or
   run `semsearch search <name> "test" --rerank`.
3. Then set `HF_HUB_OFFLINE=1`, so nothing tries the network. For an air-gapped
   host, copy the warmed cache directories over.

### Other status codes

| Status | Meaning |
|---|---|
| 400 | `rerank=true` on a server started with `--no-rerank`, or a vector mode on a server without vector search. |
| 502 | Router: a document write failed on at least one shard; `detail.shards` has every shard's status. Retry the whole request. |
| 503 | Router: fewer shards answered than `min_shards`; `detail.shards` says which timed out or failed. Also uvicorn's answer beyond its concurrency cap. |
| 401 | Missing or unknown API key. |
| 403 | A write without an admin key, or writes disabled (no admin keys configured). |
| 413 | Body larger than `SEMSEARCH_MAX_BODY_BYTES`. |
| 422 | Invalid or unknown request fields. |
| 504 | The search did not finish within `SEMSEARCH_REQUEST_TIMEOUT_S`, including the wait for a worker. |
