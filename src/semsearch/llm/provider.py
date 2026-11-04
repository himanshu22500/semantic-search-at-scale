"""LLM calls through the headless Claude Code CLI, behind a small interface.

Search never needs an LLM. The optional steps (query rewriting, LLM-as-judge)
call ``LLMProvider.complete``; the real provider runs ``claude -p`` with the
Mac's signed-in Claude Code, so there are no API keys to manage.

Every call is locked down, because prompts carry untrusted corpus text:

- ``--tools ""``: no tools at all (no shell, no file access, no web);
  ``--strict-mcp-config`` with no config: no MCP servers.
- ``disableAllHooks``: the user's hooks never run for these calls.
- ``--no-session-persistence``: no transcript is written for them.
- ``--system-prompt`` replaces Claude Code's agent prompt with the task's, and
  the run happens in an empty temp directory, so no project ``CLAUDE.md`` loads.
- ``ANTHROPIC_API_KEY``/``ANTHROPIC_AUTH_TOKEN`` are not passed on, so the
  call always uses Claude Code's own sign-in.

The owner's plan pays for every call, so ``get_provider`` wraps the provider in
``Budgeted``: a run stops at ``llm_max_calls`` (100 by default). Fable models
are never used: naming one is a configuration error.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

PREFIX = "claude-code:"
DEFAULT_TIMEOUT_SECONDS = 180.0
# Dropped from the child's environment:
# - set by a parent Claude Code session (e.g. when this runs from one); the
#   child `claude -p` must start as a fresh top-level run;
# - API credentials, which would override Claude Code's own sign-in.
DROPPED_VARS = (
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SSE_PORT",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
)


@dataclass(frozen=True)
class LLMResult:
    text: str
    structured: dict | None
    cost_usd: float


class LLMError(RuntimeError):
    """The LLM call failed, timed out, or returned no usable output."""


class BudgetExceeded(LLMError):
    """The run has used all the calls it may make (``llm_max_calls``)."""


class LLMProvider(Protocol):
    name: str

    def complete(
        self, prompt: str, *, system: str, json_schema: dict | None = None
    ) -> LLMResult: ...


def refuse_fable(model: str) -> None:
    """The owner never wants Fable models used, for anything."""
    if "fable" in model.lower():
        raise ValueError(f"Fable models are never used: {model!r}")


# --- Claude Code ----------------------------------------------------------------- #


def build_args(
    binary: str, *, model: str, system: str, json_schema: dict | None
) -> list[str]:
    """The ``claude -p`` command line. The prompt is not on it: it goes in on
    stdin, so corpus text never shows up in ``ps``."""
    args = [
        binary,
        "-p",
        "--model",
        model,
        "--output-format",
        "json",
        "--tools",
        "",
        "--strict-mcp-config",
        "--settings",
        json.dumps({"disableAllHooks": True}),
        "--no-session-persistence",
        "--system-prompt",
        system,
    ]
    if json_schema is not None:
        args += ["--json-schema", json.dumps(json_schema)]
    return args


def child_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in DROPPED_VARS}


def stdin_file(text: str):
    """The prompt as an unlinked temporary file for ``claude``'s stdin: all of
    it is there the moment the process starts (``claude -p`` gives up on input
    that is slow to arrive), and a long prompt can't fill a pipe."""
    handle = tempfile.TemporaryFile()
    handle.write(text.encode())
    handle.flush()
    handle.seek(0)
    return handle


def _result_event(stdout: bytes) -> dict:
    """The ``result`` event: the whole reply, or the last such event among
    several (a JSON array, or one event per line)."""
    text = stdout.decode(errors="replace").strip()
    try:
        whole = json.loads(text)
        events = whole if isinstance(whole, list) else [whole]
    except json.JSONDecodeError:
        events = []
        for line in text.splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    found = [event for event in events if isinstance(event, dict)]
    for event in reversed(found):
        if event.get("type") == "result":
            return event
    if found:
        return found[-1]
    raise LLMError("claude returned no JSON result")


def parse_output(stdout: bytes, *, want_structured: bool) -> LLMResult:
    data = _result_event(stdout)
    message = str(data.get("result") or "").strip()
    if data.get("is_error") or data.get("subtype") not in (None, "success"):
        status = data.get("api_error_status")
        detail = message.splitlines()[0][:200] if message else "unknown error"
        raise LLMError(f"claude error{f' {status}' if status else ''}: {detail}")
    structured = data.get("structured_output")
    if not isinstance(structured, dict):
        if want_structured:
            raise LLMError("claude returned no structured output")
        structured = None
    try:
        cost = float(data.get("total_cost_usd") or 0.0)
    except (TypeError, ValueError):
        cost = 0.0
    return LLMResult(text=message, structured=structured, cost_usd=cost)


class ClaudeCodeProvider:
    """One locked-down ``claude -p`` per call (see the module docstring)."""

    def __init__(
        self,
        model: str,
        *,
        binary: str = "claude",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        model = model.removeprefix(PREFIX).strip()
        if not model:
            raise ValueError("no Claude model named")
        refuse_fable(model)
        self.model = model
        self.binary = binary
        self.timeout = timeout
        self.name = PREFIX + model

    def complete(
        self, prompt: str, *, system: str, json_schema: dict | None = None
    ) -> LLMResult:
        args = build_args(
            self.binary, model=self.model, system=system, json_schema=json_schema
        )
        with (
            tempfile.TemporaryDirectory(prefix="semsearch-claude-") as workdir,
            stdin_file(prompt) as given,
        ):
            try:
                proc = subprocess.run(
                    args,
                    stdin=given,
                    capture_output=True,
                    cwd=workdir,
                    env=child_env(),
                    timeout=self.timeout,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise LLMError(
                    f"claude CLI not found at {self.binary} (set SEMSEARCH_CLAUDE_BIN)"
                ) from exc
            except OSError as exc:
                raise LLMError(f"could not start {self.binary}: {exc}") from exc
            except subprocess.TimeoutExpired as exc:  # run() has killed it
                raise LLMError(f"claude timed out after {self.timeout:g}s") from exc
        if not proc.stdout.strip():
            detail = proc.stderr.decode(errors="replace").strip().splitlines()
            last = (detail or ["no output"])[-1][:200]
            raise LLMError(f"claude exited {proc.returncode}: {last}")
        return parse_output(proc.stdout, want_structured=json_schema is not None)


# --- wrappers -------------------------------------------------------------------- #


class Budgeted:
    """Counts calls and refuses the one past ``max_calls``.

    A call counts when it starts, failed or not: a call that errors may still
    have been paid for."""

    def __init__(self, provider: LLMProvider, max_calls: int) -> None:
        self.provider = provider
        self.max_calls = max_calls
        self.name = provider.name
        self.calls = 0
        self.cost_usd = 0.0

    def complete(
        self, prompt: str, *, system: str, json_schema: dict | None = None
    ) -> LLMResult:
        if self.calls >= self.max_calls:
            raise BudgetExceeded(
                f"LLM call budget used up ({self.max_calls} calls); "
                "raise SEMSEARCH_LLM_MAX_CALLS to allow more"
            )
        self.calls += 1
        result = self.provider.complete(prompt, system=system, json_schema=json_schema)
        self.cost_usd += result.cost_usd
        return result


Reply = LLMResult | dict | str | BaseException


class FakeProvider:
    """A provider for tests: records every call and answers from ``responses``.

    ``responses`` is a list used in order, or a callable
    ``(prompt, *, system, json_schema) -> reply``. A reply is an ``LLMResult``,
    a dict (the structured output), a str (the text), or an exception to raise.
    """

    def __init__(
        self, responses: list[Reply] | Callable[..., Reply], *, name: str = "fake"
    ) -> None:
        self.name = name
        self.calls: list[dict[str, Any]] = []
        self._responses = responses if callable(responses) else list(responses)

    def complete(
        self, prompt: str, *, system: str, json_schema: dict | None = None
    ) -> LLMResult:
        self.calls.append(
            {"prompt": prompt, "system": system, "json_schema": json_schema}
        )
        if callable(self._responses):
            reply = self._responses(prompt, system=system, json_schema=json_schema)
        elif self._responses:
            reply = self._responses.pop(0)
        else:
            raise LLMError("FakeProvider has no responses left")
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, LLMResult):
            return reply
        if isinstance(reply, dict):
            return LLMResult(text=json.dumps(reply), structured=reply, cost_usd=0.0)
        if isinstance(reply, str):
            return LLMResult(text=reply, structured=None, cost_usd=0.0)
        raise TypeError(f"unsupported fake reply: {reply!r}")


def get_provider(settings=None) -> LLMProvider:
    """The configured provider (``llm_model = claude-code:<model>``), capped
    at ``llm_max_calls`` calls."""
    from semsearch.config import get_settings

    settings = settings or get_settings()
    spec = settings.llm_model.strip()
    if not spec.startswith(PREFIX):
        raise ValueError(
            f"llm_model must be {PREFIX}<model> (the Claude Code CLI), got {spec!r}"
        )
    provider = ClaudeCodeProvider(spec, binary=settings.claude_bin)
    return Budgeted(provider, settings.llm_max_calls)
