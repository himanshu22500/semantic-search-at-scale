"""Settings: defaults, environment parsing and validation."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from semsearch.config import Settings, get_settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """No SEMSEARCH_* variables from the shell, and no stray .env in the cwd."""
    for key in list(os.environ):
        if key.startswith("SEMSEARCH_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)


def settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_defaults():
    s = settings()
    assert s.data_dir == Path("data")
    assert s.embed_model == "BAAI/bge-small-en-v1.5"
    assert (s.embed_backend, s.embed_device) == ("auto", "auto")
    assert (s.chunk_words, s.chunk_overlap, s.shard_size) == (256, 32, 16384)
    assert s.index_type == "IVF_RQ"
    assert (s.nprobes, s.refine_factor) == (80, 4)
    assert s.query_threads == 1
    assert (s.candidates, s.rrf_k, s.rerank_depth) == (100, 60, 50)
    assert s.llm_model == "claude-code:claude-opus-5-5"
    assert s.claude_bin == "claude"
    assert (s.host, s.port) == ("127.0.0.1", 8000)
    assert s.api_keys == [] and s.admin_api_keys == [] and s.cors_origins == []
    assert s.rate_limit_rps == 50.0
    assert (s.log_level, s.log_json, s.trace_exporter) == ("info", True, "none")


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("SEMSEARCH_PORT", "9001")
    monkeypatch.setenv("SEMSEARCH_DATA_DIR", "/srv/semsearch")
    monkeypatch.setenv("SEMSEARCH_LOG_JSON", "false")
    monkeypatch.setenv("SEMSEARCH_EMBED_BACKEND", "hash")
    monkeypatch.setenv("SEMSEARCH_RATE_LIMIT_RPS", "2.5")
    s = settings()
    assert s.port == 9001
    assert s.data_dir == Path("/srv/semsearch")
    assert s.log_json is False
    assert s.embed_backend == "hash"
    assert s.rate_limit_rps == 2.5


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a, b", ["a", "b"]),
        ("a,b,c", ["a", "b", "c"]),
        (" key1 , , key2 ,", ["key1", "key2"]),
        ("single", ["single"]),
        ("", []),
        ('["x", "y,z"]', ["x", "y,z"]),  # a JSON list keeps commas inside items
        ('  ["only"]  ', ["only"]),
    ],
)
def test_comma_lists_from_env(monkeypatch, raw, expected):
    monkeypatch.setenv("SEMSEARCH_API_KEYS", raw)
    monkeypatch.setenv("SEMSEARCH_ADMIN_API_KEYS", raw)
    monkeypatch.setenv("SEMSEARCH_CORS_ORIGINS", raw)
    s = settings()
    assert s.api_keys == expected
    assert s.admin_api_keys == expected
    assert s.cors_origins == expected


def test_lists_passed_in_code():
    s = settings(api_keys=["k1", "k2"], cors_origins="https://a.example, https://b")
    assert s.api_keys == ["k1", "k2"]
    assert s.cors_origins == ["https://a.example", "https://b"]


def test_bad_json_list_is_a_validation_error(monkeypatch):
    monkeypatch.setenv("SEMSEARCH_API_KEYS", '["unterminated')
    with pytest.raises(ValidationError):
        settings()


@pytest.mark.parametrize("port", ["0", "65536", "-1", "http"])
def test_bad_port(monkeypatch, port):
    monkeypatch.setenv("SEMSEARCH_PORT", port)
    with pytest.raises(ValidationError):
        settings()


@pytest.mark.parametrize(
    "backend", ["auto", "sentence-transformers", "fastembed", "hash"]
)
def test_known_embed_backends(backend):
    assert settings(embed_backend=backend).embed_backend == backend


@pytest.mark.parametrize("backend", ["torch", "onnx", "", "HASH"])
def test_bad_embed_backend(backend):
    with pytest.raises(ValidationError, match="embed_backend"):
        settings(embed_backend=backend)


def test_query_embed_backend_is_validated_too(monkeypatch):
    assert settings().query_embed_backend == "fastembed"
    assert settings(query_embed_backend="hash").query_embed_backend == "hash"
    monkeypatch.setenv("SEMSEARCH_QUERY_EMBED_BACKEND", "torch")
    with pytest.raises(ValidationError, match="embed_backend"):
        settings()


@pytest.mark.parametrize(
    "model", ["claude-code:fable", "claude-code:claude-fable-1", "FABLE-2"]
)
def test_fable_llm_model_is_refused(model):
    with pytest.raises(ValidationError, match="Fable"):
        settings(llm_model=model)


def test_fable_from_env_is_refused(monkeypatch):
    monkeypatch.setenv("SEMSEARCH_LLM_MODEL", "claude-code:fable")
    with pytest.raises(ValidationError):
        settings()


def test_other_llm_models_are_accepted():
    assert settings(llm_model="claude-code:other").llm_model == "claude-code:other"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_words": 7},
        {"chunk_words": 4096},
        {"chunk_overlap": -1},
        {"shard_size": 0},
        {"index_type": "HNSW"},
        {"nprobes": 0},
        {"candidates": 0},
        {"candidates": 5000},
        {"rerank_depth": 501},
        {"rate_limit_rps": -1},
        {"max_body_bytes": 10},
        {"request_timeout_s": 0},
        {"log_level": "verbose"},
        {"trace_exporter": "jaeger"},
    ],
)
def test_out_of_range_values_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        settings(**kwargs)


def test_unknown_env_vars_are_ignored(monkeypatch):
    monkeypatch.setenv("SEMSEARCH_NOT_A_SETTING", "1")
    assert settings().port == 8000


def test_env_file_is_read_and_env_wins(monkeypatch, tmp_path):
    env_file = tmp_path / "custom.env"
    env_file.write_text("SEMSEARCH_PORT=9100\nSEMSEARCH_API_KEYS=f1,f2\n")
    s = Settings(_env_file=env_file)
    assert s.port == 9100
    assert s.api_keys == ["f1", "f2"]
    monkeypatch.setenv("SEMSEARCH_PORT", "9200")
    assert Settings(_env_file=env_file).port == 9200


def test_get_settings_is_cached_until_cleared(monkeypatch):
    get_settings.cache_clear()
    first = get_settings()
    assert get_settings() is first
    monkeypatch.setenv("SEMSEARCH_PORT", "9300")
    assert get_settings().port == first.port
    get_settings.cache_clear()
    assert get_settings().port == 9300
