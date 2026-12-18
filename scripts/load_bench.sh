#!/usr/bin/env bash
# Start `semsearch serve` for a collection, wait until it's ready, run the HTTP
# load test against it, then stop the server. Settings for the server come from
# the environment (e.g. SEMSEARCH_NPROBES, SEMSEARCH_QUERY_THREADS), so a
# before/after comparison is two runs with different variables and labels.
#
#   scripts/load_bench.sh msmarco-1m msmarco-1m "1,8,32" 20
#   LABEL=msmarco-1m-before SEMSEARCH_QUERY_THREADS=4 scripts/load_bench.sh msmarco-1m
#
# SHARDS (a shard map) serves a router over those shards instead of the
# collection; the queries still come from the collection:
#   SHARDS=msmarco-1m-shard-0-of-2,msmarco-1m-shard-1-of-2 \
#     scripts/load_bench.sh msmarco-1m msmarco-1m-sharded-2
set -euo pipefail

COLLECTION=${1:?collection}
LABEL=${LABEL:-${2:-$COLLECTION}}
CONCURRENCY=${3:-1,8,32}
DURATION=${4:-20}
MODES=${MODES:-bm25,vector,hybrid,hybrid+rerank}
PORT=${PORT:-18731}

# Benchmarks measure the search path, not the limiter: no rate limit, no auth.
export SEMSEARCH_RATE_LIMIT_RPS=0 SEMSEARCH_API_KEYS= SEMSEARCH_LOG_LEVEL=warning

if [ -n "${SHARDS:-}" ]; then
  SERVE=(--shards "$SHARDS")
else
  SERVE=(--collection "$COLLECTION")
fi

uv run semsearch serve "${SERVE[@]}" --port "$PORT" &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true' EXIT

for _ in $(seq 1 300); do
  if curl -fsS "http://127.0.0.1:$PORT/readyz" >/dev/null 2>&1; then break; fi
  sleep 1
done
curl -fsS "http://127.0.0.1:$PORT/readyz" >/dev/null

uv run semsearch bench load --url "http://127.0.0.1:$PORT" --collection "$COLLECTION" \
  --modes "$MODES" --concurrency "$CONCURRENCY" --duration "$DURATION" --label "$LABEL"
