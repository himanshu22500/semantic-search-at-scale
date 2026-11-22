# semantic-search-at-scale: the search API and the indexer, CPU-only.
#
#   docker build -t semsearch:local .
#   docker run --rm -v semsearch-data:/data semsearch:local build scifact
#   docker run --rm -p 8000:8000 -v semsearch-data:/data \
#       -e SEMSEARCH_COLLECTION=scifact semsearch:local
#
# The `gpu` extra (torch + sentence-transformers) is deliberately not installed:
# query embedding and the cross-encoder rerank run on the CPU through fastembed
# (ONNX Runtime). Every locked dependency ships a manylinux wheel, so the build
# needs no compiler.

ARG PYTHON_IMAGE=python:3.12-slim-bookworm
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.13

# uv publishes no bookworm-based images after 0.9, so the builder copies the
# pinned uv binary into the same base image the runtime uses. The venv's
# interpreter path (/usr/local/bin/python3.12) is then identical in both stages.
FROM ${UV_IMAGE} AS uv

# ---------------------------------------------------------------------------
# Builder: resolve the locked dependencies into /app/.venv.
# ---------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS builder

COPY --from=uv /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PYTHON=/usr/local/bin/python3.12 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependencies first, in their own layer: it is rebuilt only when the lock
# changes, not on every source edit.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --extra otel --no-install-project

# Then the project itself, installed as a regular (non-editable) wheel, so the
# runtime stage needs the venv only, not the source tree.
COPY README.md ./
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --extra otel

# ---------------------------------------------------------------------------
# Runtime: the venv on a slim Python, as a non-root user.
# ---------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime

LABEL org.opencontainers.image.title="semantic-search-at-scale" \
      org.opencontainers.image.description="Hybrid search service: BM25 (tantivy) + vectors (LanceDB), RRF fusion, optional cross-encoder rerank, FastAPI." \
      org.opencontainers.image.source="https://github.com/himanshu22500/semantic-search-at-scale" \
      org.opencontainers.image.url="https://github.com/himanshu22500/semantic-search-at-scale" \
      org.opencontainers.image.licenses="MIT"

# /data is created and owned by the service user before VOLUME, so a fresh
# named volume mounted there inherits that ownership and is writable.
RUN groupadd --gid 10001 semsearch \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /app \
        --shell /usr/sbin/nologin semsearch \
    && mkdir -p /data \
    && chown 10001:10001 /data

# Root-owned and read-only to the service user.
COPY --from=builder /app/.venv /app/.venv

ENV PATH=/app/.venv/bin:$PATH \
    VIRTUAL_ENV=/app/.venv \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SEMSEARCH_DATA_DIR=/data \
    SEMSEARCH_EMBED_BACKEND=fastembed \
    SEMSEARCH_RERANK_BACKEND=fastembed \
    SEMSEARCH_HOST=0.0.0.0 \
    HF_HOME=/data/hf-cache \
    FASTEMBED_CACHE_PATH=/data/fastembed-cache
# fastembed keeps its ONNX models in FASTEMBED_CACHE_PATH (default: under
# /tmp), so both model caches live on the volume and survive restarts.

WORKDIR /app
USER 10001:10001

VOLUME ["/data"]
EXPOSE 8000

# Liveness only. Start-up loads the embedder and the reranker (and downloads
# them on the first run), so allow a generous start period.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('SEMSEARCH_PORT', '8000') + '/healthz', timeout=4)" || exit 1

ENTRYPOINT ["semsearch"]
CMD ["serve"]
