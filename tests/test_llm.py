"""Optional LLM steps: locked-down `claude -p` calls, the call budget, query
rewriting and LLM-as-judge. All offline.

A fake `claude` script stands in for the CLI: it records how it was called and
prints a canned result. The real CLI is never run.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys

import pytest
from corpus import QUERIES

from semsearch.config import Settings
from semsearch.llm.cache import LLMCache
from semsearch.llm.judge import MAX_PASSAGE_CHARS, judge_passages, run_judge
from semsearch.llm.provider import (
    Budgeted,
    BudgetExceeded,
    ClaudeCodeProvider,
    FakeProvider,
    LLMError,
    LLMResult,
    get_provider,
)
from semsearch.llm.rewrite import rewrite_query

FAKE = """\
import json, os, sys, time
record = {
    "argv": sys.argv[1:],
    "stdin": sys.stdin.read(),
    "cwd": os.getcwd(),
    "cwd_files": os.listdir(os.getcwd()),
    "env_keys": sorted(os.environ),
}
with open(os.environ["FAKE_CLAUDE_LOG"], "w") as fh:
    json.dump(record, fh)
mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
if mode == "sleep":
    time.sleep(30)
if mode == "error":
    print(json.dumps({"type": "result", "subtype": "success", "is_error": True,
                      "api_error_status": 429, "result": "Usage limit reached\\nmore"}))
    sys.exit(1)
if mode == "crash":
    print("boom: not signed in", file=sys.stderr)
    sys.exit(2)
structured = json.loads(os.environ.get("FAKE_CLAUDE_JSON", "null"))
print(json.dumps({"type": "result", "subtype": "success", "is_error": False,
                  "result": os.environ.get("FAKE_CLAUDE_TEXT", "done"),
                  "structured_output": structured, "total_cost_usd": 0.25}))
"""

DROPPED = (
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SSE_PORT",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
)


@pytest.fixture(autouse=True)
def _cache_in_tmp(monkeypatch, tmp_path):
    # The default settings put the LLM cache under ./data: keep it out of the repo.
    monkeypatch.setenv("SEMSEARCH_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def fake_bin(tmp_path, monkeypatch):
    script = tmp_path / "bin" / "claude"
    script.parent.mkdir()
    script.write_text(f"#!{sys.executable}\n{FAKE}")
    script.chmod(0o755)
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "call.json"))
    for name in DROPPED:  # as if run from inside a Claude Code session
        monkeypatch.setenv(name, "set-by-parent")
    monkeypatch.chdir(tmp_path)
    return str(script)


def _call(tmp_path) -> dict:
    return json.loads((tmp_path / "call.json").read_text())


def _flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


# --- the Claude Code provider ---------------------------------------------------- #


def test_calls_are_locked_down_and_isolated(fake_bin, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_JSON", '{"query": "ok"}')
    schema = {"type": "object", "properties": {"query": {"type": "string"}}}
    provider = ClaudeCodeProvider("claude-opus-5-5", binary=fake_bin)
    result = provider.complete(
        "secret corpus text", system="Be brief.", json_schema=schema
    )
    assert result == LLMResult(text="done", structured={"query": "ok"}, cost_usd=0.25)
    assert provider.name == "claude-code:claude-opus-5-5"

    call = _call(tmp_path)
    argv = call["argv"]
    assert argv[0] == "-p" and _flag(argv, "--model") == "claude-opus-5-5"
    assert _flag(argv, "--output-format") == "json"
    assert _flag(argv, "--tools") == ""  # no tools at all
    assert "--strict-mcp-config" in argv and "--mcp-config" not in argv
    assert json.loads(_flag(argv, "--settings")) == {"disableAllHooks": True}
    assert "--no-session-persistence" in argv
    assert _flag(argv, "--system-prompt") == "Be brief."
    assert json.loads(_flag(argv, "--json-schema")) == schema
    # The prompt goes in on stdin, never on the command line.
    assert call["stdin"] == "secret corpus text"
    assert all("secret" not in arg for arg in argv)
    # A fresh top-level run on Claude Code's own sign-in, not an API key.
    assert not set(DROPPED) & set(call["env_keys"])
    assert "FAKE_CLAUDE_LOG" in call["env_keys"]  # the rest is passed on
    # From an empty temp directory (no project CLAUDE.md), removed afterwards.
    assert call["cwd_files"] == [] and "semsearch-claude-" in call["cwd"]
    assert os.path.realpath(call["cwd"]) != os.path.realpath(tmp_path)
    assert not os.path.exists(call["cwd"])


def test_no_schema_means_no_schema_flag(fake_bin, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_TEXT", "plain answer")
    result = ClaudeCodeProvider("m", binary=fake_bin).complete("q", system="s")
    assert result.text == "plain answer" and result.structured is None
    assert "--json-schema" not in _call(tmp_path)["argv"]


def test_errors_surface_as_llm_errors(fake_bin, monkeypatch):
    provider = ClaudeCodeProvider("m", binary=fake_bin)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "error")
    with pytest.raises(LLMError, match="claude error 429: Usage limit reached$"):
        provider.complete("x", system="s")
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "crash")
    with pytest.raises(LLMError, match="exited 2: boom: not signed in"):
        provider.complete("x", system="s")


def test_missing_structured_output_is_an_error(fake_bin):
    provider = ClaudeCodeProvider("m", binary=fake_bin)
    with pytest.raises(LLMError, match="no structured output"):
        provider.complete("x", system="s", json_schema={"type": "object"})


def test_a_hung_call_is_killed(fake_bin, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "sleep")
    provider = ClaudeCodeProvider("m", binary=fake_bin, timeout=0.5)
    with pytest.raises(LLMError, match="timed out"):
        provider.complete("x", system="s")


def test_missing_cli_is_reported(tmp_path):
    provider = ClaudeCodeProvider("m", binary=str(tmp_path / "nope"))
    with pytest.raises(LLMError, match="claude CLI not found"):
        provider.complete("x", system="s")


@pytest.mark.parametrize("model", ["fable", "claude-Fable-2", "claude-code:FABLE"])
def test_fable_is_never_used(model):
    with pytest.raises(ValueError, match="Fable"):
        ClaudeCodeProvider(model)
    with pytest.raises(ValueError, match="Fable"):
        get_provider(Settings(llm_model=f"claude-code:{model}"))


def test_the_budget_stops_the_call_past_the_cap():
    fake = FakeProvider(lambda prompt, **_: LLMResult(prompt, None, 0.5))
    budgeted = Budgeted(fake, max_calls=2)
    assert budgeted.complete("a", system="s").text == "a"
    assert budgeted.complete("b", system="s").text == "b"
    with pytest.raises(BudgetExceeded, match="2 calls"):
        budgeted.complete("c", system="s")
    assert len(fake.calls) == 2 and budgeted.calls == 2 and budgeted.cost_usd == 1.0


def test_get_provider_reads_settings(fake_bin, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="claude-code:"):
        get_provider(Settings(llm_model="openai:gpt-5"))
    # The default: the configured model, capped at llm_max_calls, and the
    # binary from SEMSEARCH_CLAUDE_BIN (the conftest points it at nothing).
    default = get_provider()
    assert isinstance(default, Budgeted) and default.max_calls == 100
    assert default.name == "claude-code:claude-opus-5-5"
    assert default.provider.binary == os.environ["SEMSEARCH_CLAUDE_BIN"]
    with pytest.raises(LLMError, match="not found"):
        default.complete("x", system="s")

    monkeypatch.setenv("SEMSEARCH_CLAUDE_BIN", fake_bin)
    monkeypatch.setenv("SEMSEARCH_LLM_MODEL", "claude-code:haiku")
    monkeypatch.setenv("SEMSEARCH_LLM_MAX_CALLS", "1")
    provider = get_provider(Settings())
    provider.complete("x", system="s")
    assert _flag(_call(tmp_path)["argv"], "--model") == "haiku"
    with pytest.raises(BudgetExceeded):
        provider.complete("y", system="s")


def test_fake_provider_replies_in_order():
    fake = FakeProvider([{"a": 1}, "text", LLMError("down")])
    assert fake.complete("1", system="s").structured == {"a": 1}
    assert fake.complete("2", system="s").text == "text"
    with pytest.raises(LLMError, match="down"):
        fake.complete("3", system="s", json_schema={})
    with pytest.raises(LLMError, match="no responses left"):
        fake.complete("4", system="s")
    assert [c["prompt"] for c in fake.calls] == ["1", "2", "3", "4"]
    assert fake.calls[2]["json_schema"] == {}


# --- query rewriting ------------------------------------------------------------- #


def test_rewrite_returns_the_keyword_query():
    fake = FakeProvider([{"query": "  black hole   gravity light escape "}])
    question = "why can't light get out of a black hole?"
    assert rewrite_query(question, provider=fake) == "black hole gravity light escape"
    (call,) = fake.calls
    assert call["prompt"] == question and "keyword" in call["system"]
    assert call["json_schema"]["required"] == ["query"]


def test_rewrite_falls_back_to_the_original_query(caplog):
    caplog.set_level(logging.WARNING, logger="semsearch.llm.rewrite")
    failing = FakeProvider([LLMError("claude timed out")])
    assert rewrite_query("espresso pressure", provider=failing) == "espresso pressure"
    assert "claude timed out" in caplog.text
    # The real provider with no CLI installed (the conftest's missing binary).
    assert rewrite_query("espresso pressure") == "espresso pressure"
    # An empty rewrite is no rewrite.
    assert rewrite_query("q", provider=FakeProvider([{"query": " "}])) == "q"


def test_rewrite_answers_are_cached_on_disk(tmp_path):
    settings = Settings(data_dir=tmp_path / "cache-here")
    first = FakeProvider([{"query": "bm25 ranking term frequency"}])
    assert rewrite_query("how does bm25 rank", settings=settings, provider=first)
    assert (tmp_path / "cache-here" / "llm-cache.jsonl").exists()
    # A later run (a new provider with nothing to say) is answered from disk.
    again = FakeProvider([])
    assert (
        rewrite_query("how does bm25 rank", settings=settings, provider=again)
        == "bm25 ranking term frequency"
    )
    assert again.calls == []
    # A failure is not cached: the next run asks again.
    flaky = FakeProvider([LLMError("down"), {"query": "fresh"}])
    assert rewrite_query("other", settings=settings, provider=flaky) == "other"
    assert rewrite_query("other", settings=settings, provider=flaky) == "fresh"
    assert len(flaky.calls) == 2


def test_cache_survives_a_torn_line(tmp_path):
    path = tmp_path / "c.jsonl"
    cache = LLMCache(path)
    cache.put("a", {"x": 1})
    with path.open("a") as fh:
        fh.write('{"key": "b", "val')  # a crash mid-write
    LLMCache(path).put("c", "kept")
    reread = LLMCache(path)
    assert reread.get("a") == {"x": 1} and reread.get("c") == "kept"
    assert reread.get("b") is None


# --- LLM-as-judge ---------------------------------------------------------------- #


def test_judge_fills_omitted_ids_with_zero(tmp_path):
    fake = FakeProvider(
        [
            {
                "labels": [
                    {"id": "a", "relevance": 2},
                    {"id": "b", "relevance": 7},  # clamped
                    {"id": "not-asked", "relevance": 2},
                ]
            }
        ]
    )
    long_text = "word " * 2000
    passages = [("a", "Espresso is coffee."), ("b", "Coffee."), ("c", long_text)]
    cache = LLMCache(tmp_path / "c.jsonl")
    labels = judge_passages("espresso", passages, fake, cache=cache)
    assert labels == {"a": 2, "b": 2, "c": 0}
    (call,) = fake.calls
    sent = json.loads(call["prompt"])
    assert sent["query"] == "espresso"
    assert [p["id"] for p in sent["passages"]] == ["a", "b", "c"]
    assert len(sent["passages"][2]["text"]) <= MAX_PASSAGE_CHARS
    assert "labels" in call["json_schema"]["properties"]
    # Cached: the same judgement costs no second call.
    assert judge_passages("espresso", passages, fake, cache=cache) == labels
    assert len(fake.calls) == 1


def test_judge_rejects_a_reply_without_labels(tmp_path):
    fake = FakeProvider([{"verdict": "fine"}])
    with pytest.raises(LLMError, match="no labels"):
        judge_passages("q", [("a", "x")], fake, cache=LLMCache(None))


def _word_match_judge(prompt: str, **_) -> dict:
    """Relevant (2) when a passage shares a 4+ letter word with the query."""
    sent = json.loads(prompt)
    words = set(re.findall(r"[a-z0-9]{4,}", sent["query"].lower()))
    return {
        "labels": [
            {
                "id": p["id"],
                "relevance": 2
                if words & set(re.findall(r"[a-z0-9]+", p["text"].lower()))
                else 0,
            }
            for p in sent["passages"]
        ]
    }


def test_run_judge_scores_every_mode(indexed, engine, tmp_path):
    settings = Settings(data_dir=tmp_path / "judge-data", llm_max_calls=10)
    fake = FakeProvider(_word_match_judge)
    lines: list[str] = []
    report = run_judge(
        indexed,
        engine=engine,
        provider=fake,
        settings=settings,
        n_queries=10,  # the tiny corpus has 3
        progress=lines.append,
    )
    assert report["collection"] == "tiny" and report["k"] == 10
    assert report["n_queries"] == len(QUERIES) == 3
    assert report["llm_calls"] == report["n_queries"] == len(fake.calls)
    assert report["judge_model"] == "fake" and len(lines) == 3
    assert set(report["results"]) == {"bm25", "vector", "hybrid"}
    for scores in report["results"].values():
        assert set(scores) == {"precision@10", "ndcg@10"}
        assert 0 < scores["precision@10"] <= 1 and 0 < scores["ndcg@10"] <= 1
    # BM25 returns exactly the word-matching passages, so it ranks them first.
    assert report["results"]["bm25"]["ndcg@10"] > 0.9

    for row in report["per_query"]:
        pooled = {doc for m in row["modes"].values() for doc in m["ranked"]}
        assert set(row["labels"]) == pooled  # the union of every mode's top k
        assert all(
            len(m["ranked"]) == len(set(m["ranked"])) for m in row["modes"].values()
        )

    # Judged once: a second run is answered from the cache.
    again = run_judge(
        indexed,
        engine=engine,
        provider=FakeProvider([]),
        settings=settings,
        n_queries=10,
        progress=print,
    )
    assert again["llm_calls"] == 0 and again["results"] == report["results"]


def test_run_judge_refuses_more_queries_than_the_budget(indexed, engine, tmp_path):
    settings = Settings(data_dir=tmp_path, llm_max_calls=5)
    with pytest.raises(ValueError, match="llm_max_calls"):
        run_judge(
            indexed,
            engine=engine,
            provider=FakeProvider([]),
            settings=settings,
            n_queries=6,
        )
    assert run_judge.__kwdefaults__["n_queries"] <= Settings().llm_max_calls
