"""Settings, read from the environment and an optional ``.env`` file.

Every setting has a working default, so nothing needs configuring for the
quickstart. See ``.env.example`` for the full list.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# A list read from the environment as `a,b,c` (or a JSON list).
CommaList = Annotated[list[str], NoDecode]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SEMSEARCH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Where downloaded corpora, embedding shards and indexes live (gitignored).
    data_dir: Path = Path("data")

    # Embeddings. `auto` uses sentence-transformers on the GPU (MPS/CUDA) when
    # the `gpu` extra is installed, and fastembed (ONNX on the CPU) otherwise.
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_backend: str = "auto"  # auto | sentence-transformers | fastembed | hash
    embed_device: str = "auto"  # auto | mps | cuda | cpu
    # Online query embedding. ONNX on the CPU by default: one short query is
    # milliseconds there, the GPU stays free for bulk ingestion, and the
    # vectors match the GPU-built corpus (scripts/embed_backends.py).
    query_embed_backend: str = "fastembed"
    # ONNX threads per query embedding / rerank call. Requests already run in
    # parallel (`search_workers`); more threads per call oversubscribe the CPU.
    query_threads: int = Field(1, ge=0, le=64)
    embed_batch_size: int = 128
    # CPU threads for ONNX inference (fastembed); 0 = let the runtime decide.
    embed_threads: int = 4

    # Chunking: word windows, so a chunk fits the model's 512-token limit.
    chunk_words: int = Field(256, ge=8, le=2048)
    chunk_overlap: int = Field(32, ge=0)
    # Chunks per checkpointed embedding shard (the unit of resume).
    shard_size: int = Field(16384, ge=1)

    # Reranking (optional stage after fusion).
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # auto: the GPU cross-encoder when the `gpu` extra is installed (much faster:
    # benchmarks/results/load-msmarco-1m-rerank-gpu.json), else ONNX on the CPU.
    rerank_backend: str = "auto"  # auto | sentence-transformers | fastembed

    # Vector index (LanceDB). `index_type` is one of LanceDB's ANN types.
    # IVF_RQ (RaBitQ codes) won the recall/latency sweep on msmarco-1m against
    # IVF_PQ, IVF_SQ and IVF_HNSW_SQ (benchmarks/results/recall-*.json); probing
    # 80 partitions costs little because a query's time is mostly fixed overhead.
    index_type: Literal["IVF_PQ", "IVF_HNSW_SQ", "IVF_SQ", "IVF_RQ", "IVF_FLAT"] = (
        "IVF_RQ"
    )
    nprobes: int = Field(80, ge=1)
    refine_factor: int = Field(4, ge=0)

    # Query path defaults.
    candidates: int = Field(100, ge=1, le=2000)  # per retriever, before fusion
    rrf_k: int = Field(60, ge=0)
    rerank_depth: int = Field(50, ge=1, le=500)

    # Optional LLM steps (query rewriting, LLM-as-judge) via headless Claude Code.
    llm_model: str = "claude-code:claude-opus-5-5"
    claude_bin: str = "claude"
    llm_max_calls: int = 100

    # API server.
    collection: str = "msmarco-100k"
    # Sharded search: a shard map (a TOML file, or comma-separated collection
    # names and http(s) URLs). Set, `semsearch serve` routes queries across the
    # shards instead of serving `collection`.
    shards: str | None = None
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    # Auth: API keys accepted in `X-API-Key` or `Authorization: Bearer`.
    # Empty = auth off (a warning is logged at start-up). Admin keys may also
    # upsert and delete documents.
    api_keys: CommaList = Field(default_factory=list)
    admin_api_keys: CommaList = Field(default_factory=list)
    # Token-bucket rate limit per API key (or client IP); 0 = off.
    rate_limit_rps: float = Field(50.0, ge=0)
    rate_limit_burst: int = Field(100, ge=1)
    # CORS: allowed origins; empty = no CORS headers (same-origin only).
    cors_origins: CommaList = Field(default_factory=list)
    # Request limits and timeouts.
    max_body_bytes: int = Field(1_048_576, ge=1024)
    request_timeout_s: float = Field(10.0, gt=0)
    search_workers: int = Field(8, ge=1, le=256)  # concurrent searches
    shutdown_grace_s: float = Field(10.0, ge=0)
    # Observability.
    log_level: Literal["debug", "info", "warning", "error"] = "info"
    log_json: bool = True
    trace_exporter: Literal["none", "console", "otlp"] = "none"

    @field_validator("api_keys", "admin_api_keys", "cors_origins", mode="before")
    @classmethod
    def _comma_list(cls, value):
        """`a,b,c` in the environment, a list in code."""
        if value is None or value == "":
            return []
        if isinstance(value, str):
            value = value.strip()
            if value.startswith("["):
                import json

                return json.loads(value)
            return [v.strip() for v in value.split(",") if v.strip()]
        return value

    @field_validator("shards", mode="before")
    @classmethod
    def _no_shards(cls, value):
        """An empty value means one collection, not a shard map named ``""``."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("embed_backend", "query_embed_backend")
    @classmethod
    def _backend(cls, value: str) -> str:
        allowed = {"auto", "sentence-transformers", "fastembed", "hash"}
        if value not in allowed:
            raise ValueError(f"embed_backend must be one of {sorted(allowed)}")
        return value

    @field_validator("llm_model")
    @classmethod
    def _no_fable(cls, value: str) -> str:
        if "fable" in value.lower():
            raise ValueError("Fable models are not used by this project")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
