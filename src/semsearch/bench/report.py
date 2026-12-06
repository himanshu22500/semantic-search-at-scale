"""The README's benchmark section, generated from ``benchmarks/results/*.json``.

Every table is followed by the exact command each row came from and the
hardware it ran on, so a reader can reproduce any number. The section lives
between ``<!-- BENCHMARKS:START -->`` and ``<!-- BENCHMARKS:END -->``;
``update_readme`` rewrites only that span.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

START = "<!-- BENCHMARKS:START -->"
END = "<!-- BENCHMARKS:END -->"
NOTE = "<!-- generated from benchmarks/results/*.json: edit those, not this -->"
KINDS = ("ingest", "relevance", "recall", "load")
MODE_LABELS = {
    "bm25": "BM25",
    "vector": "Vector",
    "hybrid": "Hybrid",
    "hybrid+rerank": "Hybrid + rerank",
}
DASH = "—"


def load_results(results_dir: Path) -> list[dict]:
    """Every benchmark result JSON in the folder (others are skipped)."""
    results = []
    for path in sorted(Path(results_dir).glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("kind") in KINDS:
            data.setdefault("_run", path.stem.removeprefix(f"{data['kind']}-"))
            results.append(data)
    return results


# formatting -----------------------------------------------------------------


def _int(value: Any) -> str:
    return f"{int(value):,}" if value is not None else DASH


def _rate(value: Any) -> str:
    return f"{float(value):,.0f}" if value else DASH


def _score(value: Any) -> str:
    return f"{float(value):.3f}" if value is not None else DASH


def _ms(value: Any) -> str:
    if value is None:
        return DASH
    value = float(value)
    return f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def _seconds(value: Any) -> str:
    if value is None:
        return DASH
    value = float(value)
    if value >= 120:
        return f"{value / 60:.1f} min"
    return f"{value:.0f} s" if value >= 10 else f"{value:.1f} s"


def _table(header: Sequence[str], align: str, rows: Iterable[Sequence[str]]) -> str:
    """A Markdown table; ``align`` has one ``l`` or ``r`` per column."""
    rule = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(rule) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _hardware(hw: dict | None) -> str:
    hw = hw or {}
    parts = [str(hw.get("chip") or hw.get("machine") or "unknown CPU")]
    if hw.get("ram_gb"):
        parts.append(f"{hw['ram_gb']} GB RAM")
    system = hw.get("os") or hw.get("system")
    if system:
        parts.append(str(system))
    return ", ".join(parts)


def _command(command: str | None) -> str | None:
    if not command:
        return None
    program, _, rest = command.strip().partition(" ")
    program = Path(program).name  # never a local path in the README
    return f"{program} {rest}".strip()


def _provenance(result: dict, hardware: dict | None = None) -> str:
    meta = result.get("metadata") or {}
    parts = []
    command = _command(meta.get("command"))
    if command:
        parts.append(f"`{command}`")
    parts.append(_hardware(hardware or meta.get("hardware")))
    load = meta.get("load_avg")
    # an ingest report is written after the job: its load average says nothing
    # about the conditions the embedding ran in
    if load and result.get("kind") != "ingest":
        parts.append(f"load avg {load[0]:g} (shared machine)")
    git = meta.get("git") or {}
    if git.get("commit"):
        dirty = " + uncommitted changes" if git.get("dirty") else ""
        parts.append(f"commit `{git['commit']}`{dirty}")
    if meta.get("timestamp"):
        parts.append(str(meta["timestamp"])[:10])
    return " · ".join(parts)


def _footer(lines: Iterable[str]) -> str:
    unique = list(dict.fromkeys(lines))
    return "\n".join(f"- {line}" for line in unique)


def _section(title: str, intro: str, table: str, footer: str) -> str:
    return f"### {title}\n\n{intro}\n\n{table}\n\n{footer}"


# one section per kind ----------------------------------------------------------


def _ingest(results: list[dict]) -> str:
    results = sorted(results, key=lambda r: r["summary"].get("docs") or 0)
    rows, footer = [], []
    for r in results:
        s = r["summary"]
        emb = s.get("embedding") or {}
        vec = s.get("vector_index") or {}
        bm = s.get("bm25") or {}
        model = str(emb.get("model") or DASH).split("/")[-1]
        build = []
        if vec:
            seconds = float(vec.get("load_seconds") or 0) + float(
                vec.get("index_seconds") or 0
            )
            build.append(f"LanceDB {vec.get('index_type')} {_seconds(seconds)}")
        if bm:
            build.append(f"BM25 {_seconds(bm.get('seconds'))}")
        rows.append(
            [
                r["collection"],
                _int(s.get("docs")),
                _int(s.get("chunks")),
                f"{model} ({emb.get('device') or DASH})",
                _rate(emb.get("chunks_per_sec")),
                _rate(emb.get("docs_per_sec")),
                ", ".join(build) or DASH,
            ]
        )
        footer.append(_provenance(r, s.get("hardware")))
    table = _table(
        [
            "Collection",
            "Docs",
            "Chunks",
            "Model (device)",
            "Chunks/s",
            "Docs/s",
            "Index build",
        ],
        "lrrlrrl",
        rows,
    )
    intro = (
        "Embedding throughput is model time over the shards embedded in that "
        "collection; index build is LanceDB load + ANN training, and tantivy."
    )
    return _section("Ingestion", intro, table, _footer(footer))


def _relevance(results: list[dict]) -> str:
    results = sorted(results, key=lambda r: (r.get("n_docs") or 0, r["collection"]))
    modes: list[str] = []
    for r in results:
        modes += [m for m in r["results"] if m not in modes]
    known = [m for m in MODE_LABELS if m in modes]
    modes = known + [m for m in modes if m not in MODE_LABELS]
    rows, footer = [], []
    for r in results:
        best = max((v.get("ndcg@10", 0.0) for v in r["results"].values()), default=0)
        cells = []
        for mode in modes:
            v = r["results"].get(mode)
            if v is None:
                cells.append(DASH)
                continue
            cell = f"{_score(v.get('ndcg@10'))} / {_score(v.get('recall@100'))}"
            cells.append(f"**{cell}**" if v.get("ndcg@10") == best else cell)
        rows.append([r["collection"], _int(r.get("n_queries")), *cells])
        footer.append(_provenance(r))
    table = _table(
        ["Collection", "Queries", *[MODE_LABELS.get(m, m) for m in modes]],
        "lr" + "r" * len(modes),
        rows,
    )
    intro = (
        "nDCG@10 / recall@100 on the collection's public qrels, ranking "
        "documents (best chunk per document); best nDCG@10 per row in bold."
    )
    return _section("Relevance", intro, table, _footer(footer))


def _frontier(rows: list[dict], key: str) -> list[dict]:
    """The rows no other row beats on both recall and p50 latency."""
    kept: list[dict] = []
    best = -1.0
    for row in sorted(rows, key=lambda r: (r["latency_ms"]["p50"], -r[key])):
        if row[key] > best:
            kept.append(row)
            best = row[key]
    return kept


def _recall(results: list[dict]) -> str:
    results = sorted(results, key=lambda r: (r.get("rows") or 0, r["collection"]))
    k = int(results[0].get("k", 10))
    key = f"recall@{k}"
    rows, footer = [], []
    for r in results:
        name, n = r["collection"], _int(r.get("rows"))
        by_type: dict[str, list[dict]] = {}
        for row in r["results"]:
            by_type.setdefault(row["index_type"], []).append(row)
        for index_type, sweep in by_type.items():
            for row in _frontier(sweep, key):
                rows.append(
                    [
                        name,
                        n,
                        index_type,
                        str(row["nprobes"]) if row["nprobes"] is not None else DASH,
                        str(row["refine_factor"])
                        if row["refine_factor"] is not None
                        else DASH,
                        _score(row.get(key)),
                        _ms(row["latency_ms"].get("p50")),
                        _ms(row["latency_ms"].get("p95")),
                    ]
                )
        exact = r.get("exact") or {}
        if exact.get("flat_scan_latency_ms"):
            lat = exact["flat_scan_latency_ms"]
            rows.append(
                [
                    name,
                    n,
                    "none (exact scan)",
                    DASH,
                    DASH,
                    _score(exact.get(f"flat_scan_{key}")),
                    _ms(lat.get("p50")),
                    _ms(lat.get("p95")),
                ]
            )
        footer.append(_provenance(r))
    table = _table(
        [
            "Collection",
            "Rows",
            "Index",
            "nprobes",
            "refine",
            f"Recall@{k}",
            "p50 ms",
            "p95 ms",
        ],
        "lrlrrrrr",
        rows,
    )
    intro = (
        f"Recall@{k} of the ANN index against exact brute-force search, and the "
        "latency of the vector search alone. Only the rows on the recall/latency "
        "frontier are shown; the JSON has the full sweep."
    )
    return _section("ANN recall", intro, table, _footer(footer))


def _load(results: list[dict]) -> str:
    results = sorted(results, key=lambda r: (r["collection"], r.get("_run", "")))
    with_errors = any(run.get("errors") for r in results for run in r["runs"])
    rows, footer = [], []
    for r in results:
        for run in r["runs"]:
            lat = run["latency_ms"]
            row = [
                str(r.get("_run") or r["collection"]),
                MODE_LABELS.get(run["mode"], run["mode"]),
                str(run["concurrency"]),
                f"{run['qps']:,.1f}",
                _ms(lat.get("p50")),
                _ms(lat.get("p95")),
                _ms(lat.get("p99")),
            ]
            if with_errors:
                row.append(f"{run.get('errors', 0)}/{run.get('count', 0)}")
            rows.append(row)
        footer.append(_provenance(r))
    header = ["Run", "Mode", "Concurrency", "QPS", "p50 ms", "p95 ms", "p99 ms"]
    if with_errors:
        header.append("Errors")
    table = _table(header, "llrrrrr" + ("r" if with_errors else ""), rows)
    intro = (
        "Closed-loop HTTP load on `GET /api/search` (k = 10): client-side "
        "latency, and successful queries per second."
    )
    return _section("Latency and throughput", intro, table, _footer(footer))


RENDERERS: dict[str, Callable[[list[dict]], str]] = {
    "ingest": _ingest,
    "relevance": _relevance,
    "recall": _recall,
    "load": _load,
}


def render_markdown(results: Sequence[dict]) -> str:
    """One table per kind of benchmark, in pipeline order."""
    sections = []
    for kind in KINDS:
        of_kind = [r for r in results if r.get("kind") == kind]
        if of_kind:
            sections.append(RENDERERS[kind](of_kind))
    if not sections:
        return (
            "_No results yet: the `semsearch bench` commands write them to "
            "`benchmarks/results/`._\n"
        )
    return "\n\n".join(sections) + "\n"


def update_readme(readme: Path, results_dir: Path) -> bool:
    """Replace the text between the benchmark markers with freshly rendered
    tables. Returns whether the README changed."""
    readme = Path(readme)
    text = readme.read_text()
    start, end = text.find(START), text.find(END)
    if start < 0 or end < 0 or end < start:
        raise ValueError(f"{readme} has no {START} ... {END} section")
    body = render_markdown(load_results(results_dir)).strip()
    updated = f"{text[: start + len(START)]}\n{NOTE}\n\n{body}\n\n{text[end:]}"
    if updated == text:
        return False
    readme.write_text(updated)
    return True
