"""Settings, read from the environment and an optional ``.env`` file.

Every setting has a working default, so nothing needs configuring for the
quickstart. See ``.env.example`` for the full list.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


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
    embed_batch_size: int = 128
    # CPU threads for ONNX inference (fastembed); 0 = let the runtime decide.
    embed_threads: int = 4

    # Chunking: word windows, so a chunk fits the model's 512-token limit.
    chunk_words: int = 256
    chunk_overlap: int = 32
    # Chunks per checkpointed embedding shard (the unit of resume).
    shard_size: int = 16384

    # Reranking (optional stage after fusion).
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_backend: str = "auto"  # auto | sentence-transformers | fastembed

    # Vector index (LanceDB). `index_type` is one of LanceDB's ANN types.
    index_type: str = "IVF_PQ"
    nprobes: int = 20
    refine_factor: int = 4

    # Query path defaults.
    candidates: int = 100  # per retriever, before fusion
    rrf_k: int = 60
    rerank_depth: int = 50

    # Optional LLM steps (query rewriting, LLM-as-judge) via headless Claude Code.
    llm_model: str = "claude-code:claude-opus-5-5"
    claude_bin: str = "claude"
    llm_max_calls: int = 100

    # API server.
    collection: str = "msmarco-100k"
    host: str = "127.0.0.1"
    port: int = 8000


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
