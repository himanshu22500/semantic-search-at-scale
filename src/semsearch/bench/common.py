"""What every benchmark result carries, and where it is written.

A number in the README is only worth something if it can be reproduced, so each
result JSON records the hardware, the package versions, the git commit (and
whether the tree had uncommitted changes), the command, the seed and the
parameters it ran with.
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, TypeVar

import pyarrow.parquet as pq

from semsearch.collection import Collection
from semsearch.ingest import hardware
from semsearch.metrics import percentile

T = TypeVar("T")

RESULTS_DIR = Path("benchmarks/results")

# Distributions whose versions shape the numbers: the package itself, the index
# engines, the array stack and the embedding / reranking runtimes.
PACKAGES = (
    "semantic-search-at-scale",
    "lancedb",
    "pylance",
    "tantivy",
    "numpy",
    "pyarrow",
    "fastembed",
    "onnxruntime",
    "torch",
    "sentence-transformers",
)


def package_versions(packages: Sequence[str] = PACKAGES) -> dict[str, str | None]:
    """Installed version of each distribution; ``None`` when it is absent."""
    versions: dict[str, str | None] = {}
    for name in packages:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git(*args: str) -> str | None:
    # Ask the repository the code was loaded from, not the current directory.
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_info() -> dict[str, Any]:
    """The short commit hash and whether tracked files had uncommitted changes
    (both ``None`` outside a git checkout)."""
    commit = _git("rev-parse", "--short", "HEAD")
    dirty: bool | None = None
    if commit is not None:
        status = _git("status", "--porcelain", "--untracked-files=no")
        dirty = None if status is None else bool(status)
    return {"commit": commit, "dirty": dirty}


def command_line(argv: Sequence[str] | None = None) -> str:
    """The command that ran, with the program's directory dropped: a path to a
    virtualenv says nothing about the run and would leak a home directory."""
    args = list(sys.argv if argv is None else argv)
    if args:
        args[0] = Path(args[0]).name
    return " ".join(args)


def metadata(seed: int | None = None, params: dict | None = None) -> dict[str, Any]:
    return {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": command_line(),
        "seed": seed,
        "params": params,
        "hardware": hardware(),
        # The machine is shared: the load average when the run ended puts the
        # latency numbers in context (cores busy with other work).
        "load_avg": [round(x, 2) for x in os.getloadavg()],
        "versions": package_versions(),
        "git": git_info(),
    }


def write_result(
    kind: str, name: str, report: dict, results_dir: Path = RESULTS_DIR
) -> Path:
    """Write ``<results_dir>/<kind>-<name>.json`` atomically; returns its path."""
    safe = re.sub(r"[^\w.+-]", "_", name)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{kind}-{safe}.json"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, path)
    return path


def seeded_sample(items: Sequence[T], n: int | None, seed: int) -> list[T]:
    """``n`` items drawn without replacement, kept in their original order; all
    of them when ``n`` is ``None`` or not smaller than ``len(items)``."""
    if n is None or n >= len(items):
        return list(items)
    picked = sorted(random.Random(seed).sample(range(len(items)), max(0, n)))
    return [items[i] for i in picked]


def load_queries(collection: Collection) -> list[tuple[str, str]]:
    """The collection's ``(query_id, text)`` pairs, in file order."""
    table = pq.read_table(collection.queries, columns=["query_id", "text"])
    return list(
        zip(
            [str(q) for q in table.column("query_id").to_pylist()],
            [str(t) for t in table.column("text").to_pylist()],
            strict=True,
        )
    )


def latency_summary(
    values_ms: Sequence[float], quantiles: Sequence[int] = (50, 95)
) -> dict[str, float]:
    """Mean and percentiles of latencies already in milliseconds."""
    summary = {"mean": round(sum(values_ms) / len(values_ms), 3) if values_ms else 0.0}
    for q in quantiles:
        summary[f"p{q}"] = round(percentile(values_ms, q), 3)
    return summary


def mean_stages(timings: Sequence[dict[str, float]]) -> dict[str, float]:
    """Mean of each stage over the requests that ran it."""
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for entry in timings:
        for stage, ms in entry.items():
            totals[stage] = totals.get(stage, 0.0) + float(ms)
            counts[stage] = counts.get(stage, 0) + 1
    return {stage: round(totals[stage] / counts[stage], 3) for stage in totals}


def split_mode(mode: str) -> tuple[str, bool]:
    """``hybrid+rerank`` -> (``hybrid``, True); ``bm25`` -> (``bm25``, False)."""
    base, plus, extra = mode.partition("+")
    if plus and extra != "rerank":
        raise ValueError(f"unknown mode {mode!r}: the only suffix is '+rerank'")
    if base not in ("bm25", "vector", "hybrid"):
        raise ValueError(f"unknown mode {mode!r}: use bm25, vector or hybrid")
    return base, bool(plus)
