"""A tiny on-disk cache of LLM answers, so a repeated run spends no calls.

One JSONL file (``<data_dir>/llm-cache.jsonl``), one ``{"key", "task",
"value"}`` line per answer, appended as answers come in: an interrupted run
keeps everything it already paid for. The key is a sha256 of the model, the
task (with a version, bumped when its prompt changes) and the input.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from semsearch.config import get_settings

FILENAME = "llm-cache.jsonl"


def cache_key(model: str, task: str, payload: Any) -> str:
    blob = json.dumps([model, task, payload], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class LLMCache:
    """Read once on first use, then appended to. ``path=None``: memory only."""

    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path is not None else None
        self._entries: dict[str, Any] | None = None

    def _load(self) -> dict[str, Any]:
        if self._entries is None:
            self._entries = {}
            if self.path is not None and self.path.exists():
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    try:
                        row = json.loads(line)
                        self._entries[row["key"]] = row["value"]
                    except (json.JSONDecodeError, KeyError, TypeError):
                        continue  # a line torn by a crash mid-write
        return self._entries

    def get(self, key: str) -> Any | None:
        return self._load().get(key)

    def put(self, key: str, value: Any, *, task: str = "") -> None:
        self._load()[key] = value
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"key": key, "task": task, "value": value}) + "\n"
        with self.path.open("a+b") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            if size:  # start on a fresh line even after a torn write
                fh.seek(size - 1)
                if fh.read(1) != b"\n":
                    line = "\n" + line
            fh.write(line.encode())


def open_cache(settings=None) -> LLMCache:
    """The cache in ``settings.data_dir``."""
    settings = settings or get_settings()
    return LLMCache(Path(settings.data_dir) / FILENAME)
