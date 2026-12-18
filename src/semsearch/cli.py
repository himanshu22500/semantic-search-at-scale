"""``semsearch``: download, ingest, index, search, serve and benchmark."""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer
from dotenv import load_dotenv

load_dotenv()

from semsearch import datasets  # noqa: E402
from semsearch.collection import Collection  # noqa: E402
from semsearch.config import get_settings  # noqa: E402

app = typer.Typer(
    help="Hybrid semantic search at scale: ingest, index, search, benchmark.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
bench_app = typer.Typer(help="Benchmarks; each writes JSON to benchmarks/results/.")
app.add_typer(bench_app, name="bench")


def _collection(name: str) -> Collection:
    return Collection.open(get_settings().data_dir, name)


SHARD_HELP = "i/N: work on shard i (0-based) of N, the collection <name>-shard-i-of-N"


SHARDS_HELP = "shard map: a TOML file, or comma-separated collections and http(s) URLs"


def _shard_map(spec: str):
    from semsearch.router import load_shard_map

    try:
        return load_shard_map(spec)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--shards") from None


def _shard_name(name: str, shard: str | None) -> str:
    """The collection a ``--shard i/N`` option names."""
    if not shard:
        return name
    from semsearch.sharding import parse_shard, shard_collection_name

    try:
        index, count = parse_shard(shard)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--shard") from None
    return shard_collection_name(name, index, count)


@app.command()
def download(name: str) -> None:
    """Download a collection: scifact | nfcorpus | fiqa | msmarco-<N> (100k, 1m)."""
    started = time.perf_counter()
    meta = datasets.download(name, get_settings().data_dir)
    typer.echo(
        f"{name}: {meta['n_docs']:,} docs, {meta['n_queries']:,} queries with qrels "
        f"({time.perf_counter() - started:.1f}s)\nlicence: {meta['licence']}"
    )


@app.command()
def ingest(
    name: str,
    backend: str | None = typer.Option(
        None, help="sentence-transformers | fastembed | hash"
    ),
    model: str | None = typer.Option(
        None, help="embedding model (default from settings)"
    ),
    batch_size: int | None = typer.Option(None, help="embedding batch size"),
    max_rate: float = typer.Option(0.0, help="throttle: max chunks/s (0 = no cap)"),
    limit_shards: int | None = typer.Option(
        None, help="stop after this many new shards"
    ),
    force: bool = typer.Option(False, help="re-chunk and re-embed from scratch"),
    reuse_from: str | None = typer.Option(
        None, help="comma-separated collections whose identical shards to reuse"
    ),
    shard: str | None = typer.Option(
        None, help=SHARD_HELP + ": split off its documents, then ingest them"
    ),
) -> None:
    """Normalise, chunk and embed a collection, in resumable shards."""
    from semsearch.embed import load_embedder
    from semsearch.ingest import embed, prepare

    settings = get_settings()
    if shard:
        from semsearch.sharding import parse_shard, split_corpus

        target = _shard_name(name, shard)
        split = split_corpus(_collection(name), *parse_shard(shard), force=force)
        typer.echo(
            f"shard {shard}: {split['n_docs']:,} of {split['source_docs']:,} docs "
            f"of {name} -> {target}"
        )
        name = target
    collection = _collection(name)
    chunks = prepare(
        collection,
        chunk_words=settings.chunk_words,
        chunk_overlap=settings.chunk_overlap,
        shard_size=settings.shard_size,
        force=force,
    )
    typer.echo(
        f"chunks: {chunks['n_docs']:,} docs -> {chunks['n_chunks']:,} chunks in "
        f"{len(chunks['shards'])} shards ({chunks['seconds']}s)"
    )
    backend = backend or settings.embed_backend
    batch = batch_size or settings.embed_batch_size
    embedder = load_embedder(
        model or settings.embed_model,
        backend=backend,
        device=settings.embed_device,
        batch_size=batch,
        threads=settings.embed_threads,
    )
    device = getattr(embedder, "device", "cpu")

    def progress(stat, done, total, rate):
        eta = (total - done) / rate if rate else 0
        typer.echo(
            f"  {stat.name}: {stat.n:,} chunks in {stat.seconds:.1f}s "
            f"({stat.rate:,.0f}/s) | {done:,}/{total:,} | avg {rate:,.0f}/s "
            f"| eta {eta / 60:.1f} min",
        )

    manifest = embed(
        collection,
        embedder,
        backend=backend,
        device=device,
        batch_size=batch,
        max_rate=max_rate,
        limit_shards=limit_shards,
        force=force,
        reuse_from=[_collection(n.strip()) for n in (reuse_from or "").split(",") if n],
        progress=progress,
    )
    typer.echo(
        f"embeddings: {manifest['n_embedded']:,} chunks, "
        f"{manifest['chunks_per_sec']:,} chunks/s, {manifest['docs_per_sec']:,} "
        f"docs/s ({embedder.name} on {device}); complete={manifest['complete']}"
    )


@app.command()
def index(
    name: str,
    index_type: str | None = typer.Option(
        None, help="IVF_PQ | IVF_HNSW_SQ | IVF_SQ | ..."
    ),
    partitions: int | None = typer.Option(None, help="IVF partitions (default √n)"),
    sub_vectors: int | None = typer.Option(None, help="PQ sub-vectors (default dim/8)"),
    vector: bool = typer.Option(True, help="build the vector index"),
    bm25: bool = typer.Option(True, help="build the BM25 index"),
    shard: str | None = typer.Option(None, help=SHARD_HELP),
) -> None:
    """Build the vector (LanceDB) and keyword (tantivy BM25) indexes."""
    from semsearch import bm25 as bm25_index
    from semsearch import vector_index

    collection = _collection(_shard_name(name, shard))
    if bm25:
        manifest = bm25_index.build(collection)
        typer.echo(
            f"bm25: {manifest['docs']:,} chunks in {manifest['seconds']}s "
            f"({manifest['disk_bytes'] / 2**20:.0f} MiB)"
        )
    if vector:
        manifest = vector_index.build(
            collection,
            index_type=index_type or get_settings().index_type,
            num_partitions=partitions,
            num_sub_vectors=sub_vectors,
        )
        typer.echo(
            f"vector: {manifest['rows']:,} rows, {manifest['index_type']} "
            f"(load {manifest['load_seconds']}s, "
            f"index {manifest.get('index_seconds', 0)}s, "
            f"{manifest['disk_bytes'] / 2**20:.0f} MiB)"
        )


@app.command()
def build(
    name: str,
    max_rate: float = typer.Option(0.0),
    shard: str | None = typer.Option(None, help=SHARD_HELP),
) -> None:
    """download + ingest + index, skipping what's already done."""
    _shard_name(name, shard)  # a bad --shard fails before the download
    collection = _collection(name)
    if not collection.corpus.exists():
        download(name)
    ingest(
        name,
        backend=None,
        model=None,
        batch_size=None,
        max_rate=max_rate,
        limit_shards=None,
        force=False,
        reuse_from=None,
        shard=shard,
    )
    index(
        name,
        index_type=None,
        partitions=None,
        sub_vectors=None,
        vector=True,
        bm25=True,
        shard=shard,
    )


def _with_shards(name: str | None, rest: str | None, shards: str | None, what: str):
    """With ``--shards`` there is no collection name, so the first positional
    argument is the ``what`` (the query, the file)."""
    if shards:
        if rest is not None:
            raise typer.BadParameter(f"with --shards, pass only the {what}")
        return None, name
    if name is None or rest is None:
        raise typer.BadParameter(f"pass a collection name and the {what}")
    return name, rest


@app.command()
def search(
    name: str = typer.Argument(..., help="collection (with --shards: the query)"),
    query: str | None = typer.Argument(None, help="the query"),
    mode: str = typer.Option("hybrid", help="bm25 | vector | hybrid"),
    k: int = typer.Option(10),
    rerank: bool = typer.Option(False, help="cross-encoder rerank of the top 50"),
    source: str | None = typer.Option(None, help="filter: comma-separated sources"),
    min_words: int | None = typer.Option(None),
    max_words: int | None = typer.Option(None),
    rewrite: bool = typer.Option(False, help="rewrite the query with Claude first"),
    as_json: bool = typer.Option(False, "--json"),
    shards: str | None = typer.Option(
        None, help=SHARDS_HELP + "; search every shard and merge the results"
    ),
) -> None:
    """Search a collection, or every shard of a sharded one, from the terminal."""
    from semsearch.filters import Filters
    from semsearch.router import ShardsUnavailable, open_router
    from semsearch.search import SearchParams, open_engine

    collection, text = _with_shards(name, query, shards, "query")
    query = str(text)
    settings = get_settings()
    if rewrite:
        from semsearch.llm.rewrite import rewrite_query

        query = rewrite_query(query, settings=settings)
        typer.echo(f"rewritten: {query}", err=True)
    vectors = mode != "bm25"
    engine = (
        open_router(_shard_map(shards), rerank=rerank, with_vectors=vectors)
        if shards
        else open_engine(
            _collection(str(collection)), rerank=rerank, with_vectors=vectors
        )
    )
    try:
        result = engine.search(
            query,
            SearchParams(
                k=k,
                mode=mode,
                rerank=rerank,
                filters=Filters(
                    source=source, min_words=min_words, max_words=max_words
                ),
                candidates=settings.candidates,
                rerank_depth=settings.rerank_depth,
                rrf_k=settings.rrf_k,
                nprobes=settings.nprobes,
                refine_factor=settings.refine_factor,
            ),
        )
    except ShardsUnavailable as exc:
        typer.echo(json.dumps(exc.to_dict(), indent=2), err=True)
        raise typer.Exit(1) from None
    finally:
        engine.close()
    if as_json:
        typer.echo(json.dumps(result.to_dict(), indent=2))
        return
    for i, hit in enumerate(result.hits, start=1):
        text = hit.text if len(hit.text) < 160 else hit.text[:157] + "..."
        where = f"{hit.shard} " if hit.shard else ""
        typer.echo(
            f"{i:>2}. {where}[{hit.doc_id}] {hit.score:.4f} {hit.ranks}\n    {text}"
        )
    typer.echo(f"timings (ms): {result.timings_ms}")
    for call in getattr(result, "shards", []):
        typer.echo(f"shard {call.shard}: {call.status} in {call.ms:g} ms")
    if getattr(result, "partial", False):
        typer.echo("partial results: not every shard answered")


@app.command()
def info(name: str) -> None:
    """Show what's been downloaded, embedded and indexed for a collection."""
    typer.echo(json.dumps(_collection(name).info(), indent=2, default=str))


@app.command()
def serve(
    collection: str | None = typer.Option(None, help="collection to serve"),
    shards: str | None = typer.Option(
        None, help=SHARDS_HELP + "; serve as a router over the shards"
    ),
    host: str | None = typer.Option(None),
    port: int | None = typer.Option(None),
    rerank: bool = typer.Option(True, help="load the cross-encoder at start-up"),
    workers: int = typer.Option(1),
) -> None:
    """Run the FastAPI search API and the search UI."""
    import os

    import uvicorn

    settings = get_settings()
    if collection and shards:
        raise typer.BadParameter("pass --collection or --shards, not both")
    # An explicit --collection serves that collection even when
    # SEMSEARCH_SHARDS is set; the app reads both from the environment.
    spec = "" if collection else (shards or settings.shards or "")
    if spec:
        _shard_map(spec)  # a bad map fails here, before the server starts
    os.environ["SEMSEARCH_COLLECTION"] = collection or settings.collection
    os.environ["SEMSEARCH_SHARDS"] = spec
    os.environ["SEMSEARCH_SERVE_RERANK"] = "1" if rerank else "0"
    uvicorn.run(
        "semsearch.api:create_app",
        factory=True,
        host=host or settings.host,
        port=port or settings.port,
        workers=workers,
        log_level="warning",
        access_log=False,  # the app writes structured JSON access logs
        timeout_graceful_shutdown=int(settings.shutdown_grace_s),
        limit_concurrency=max(64, settings.search_workers * 16),
    )


def _read_docs(path: Path) -> list[dict]:
    """Documents from a JSONL file: one ``{"doc_id", "text", ...}`` per line."""
    docs = []
    with path.open() as fh:
        for line in fh:
            if line.strip():
                docs.append(json.loads(line))
    return docs


def _routed_write(shards: str, write) -> None:
    """Run a write through a router over the shard map; print the totals."""
    from semsearch.router import ShardWriteError, open_router

    router = open_router(_shard_map(shards))
    try:
        typer.echo(json.dumps(write(router)))
    except ShardWriteError as exc:
        typer.echo(json.dumps(exc.to_dict(), indent=2), err=True)
        raise typer.Exit(1) from None
    finally:
        router.close()


@app.command()
def upsert(
    name: str = typer.Argument(..., help="collection (with --shards: the JSONL file)"),
    path: Path | None = typer.Argument(
        None, help="JSONL: doc_id, text, title?, source?"
    ),
    batch: int = typer.Option(1000, help="documents per write"),
    shards: str | None = typer.Option(
        None, help=SHARDS_HELP + "; each document goes to the shard that owns it"
    ),
) -> None:
    """Insert or replace documents in a built collection (idempotent)."""
    from semsearch.router import sum_results
    from semsearch.search import open_engine
    from semsearch.updates import upsert_documents

    collection, file = _with_shards(
        name, None if path is None else str(path), shards, "JSONL file"
    )
    docs = _read_docs(Path(str(file)))
    batches = [docs[start : start + batch] for start in range(0, len(docs), batch)]
    if shards:
        _routed_write(
            shards,
            lambda router: sum_results([router.upsert(part) for part in batches]),
        )
        return
    target = _collection(str(collection))
    engine = open_engine(target)
    totals: dict[str, float] = {}
    for part in batches:
        result = upsert_documents(target, part, engine.embedder)
        for key, value in result.items():
            totals[key] = totals.get(key, 0) + value
    typer.echo(json.dumps(totals))


@app.command()
def delete(
    name: str | None = typer.Argument(
        None, help="collection (with --shards: the first doc id)"
    ),
    doc_ids: list[str] = typer.Argument(None, help="doc ids to delete"),
    from_file: Path | None = typer.Option(None, help="file with one doc id per line"),
    shards: str | None = typer.Option(
        None, help=SHARDS_HELP + "; each document is deleted from its own shard"
    ),
) -> None:
    """Delete documents (every chunk of them) from a built collection."""
    from semsearch.router import sum_results
    from semsearch.updates import delete_documents

    ids = list(doc_ids or [])
    if from_file:
        ids += [line.strip() for line in from_file.read_text().splitlines()]
    if shards:
        ids = ([name] if name else []) + ids
        _routed_write(shards, lambda router: sum_results([router.delete(ids)]))
        return
    if name is None:
        raise typer.BadParameter("pass the collection name")
    typer.echo(json.dumps(delete_documents(_collection(name), ids)))


@app.command()
def reindex(
    name: str,
    index_type: str | None = typer.Option(None, help="change the ANN index type"),
    bm25_only: bool = typer.Option(False, help="only rebuild the BM25 index"),
) -> None:
    """Migrate the index schema and rebuild BM25 + ANN from the vector table."""
    from semsearch.updates import reindex as run_reindex

    typer.echo(
        json.dumps(
            run_reindex(_collection(name), index_type=index_type, bm25_only=bm25_only)
        )
    )


def _csv(value: str, cast=str) -> list:
    return [cast(v.strip()) for v in value.split(",") if v.strip()]


def _save(kind: str, name: str, report: dict) -> None:
    from semsearch.bench.common import write_result

    typer.echo(f"wrote {write_result(kind, name, report)}")


@bench_app.command("ingest")
def bench_ingest(name: str) -> None:
    """Record ingestion throughput from the collection's ingest manifests."""
    from semsearch.bench.ingest import ingest_report

    report = ingest_report(_collection(name))
    typer.echo(json.dumps(report["summary"], indent=2))
    _save("ingest", name, report)


@bench_app.command("relevance")
def bench_relevance(
    name: str,
    modes: str = typer.Option("bm25,vector,hybrid,hybrid+rerank"),
    max_queries: int | None = typer.Option(
        None, help="evaluate a seeded random sample of N queries"
    ),
    candidates: int = typer.Option(300, help="per-retriever depth before fusion"),
    rerank_depth: int = typer.Option(100, help="fused hits the cross-encoder sees"),
    seed: int = typer.Option(13),
) -> None:
    """nDCG@10 / recall@100 / MRR@10 on the collection's qrels, per mode."""
    from semsearch.bench.relevance import run_relevance

    report = run_relevance(
        _collection(name),
        modes=_csv(modes),
        max_queries=max_queries,
        candidates=candidates,
        rerank_depth=rerank_depth,
        seed=seed,
        progress=typer.echo,
    )
    typer.echo(json.dumps(report["results"], indent=2))
    _save("relevance", name, report)


@bench_app.command("recall")
def bench_recall(
    name: str,
    queries: int = typer.Option(500, help="sample size"),
    nprobes: str = typer.Option("5,10,20,40,80", help="nprobes values to sweep"),
    refine: str = typer.Option("1,4,10", help="refine_factor values to sweep"),
    index_types: str = typer.Option(
        None, help="also rebuild and sweep these ANN types, e.g. IVF_PQ,IVF_HNSW_SQ"
    ),
    seed: int = typer.Option(13),
    label: str | None = typer.Option(None, help="results file suffix"),
) -> None:
    """ANN recall@10 against exact brute-force search, and its latency."""
    from semsearch.bench.recall import run_recall

    report = run_recall(
        _collection(name),
        n_queries=queries,
        nprobes=_csv(nprobes, int),
        refine=_csv(refine, int),
        index_types=_csv(index_types) if index_types else None,
        seed=seed,
        progress=typer.echo,
    )
    _save("recall", label or name, report)


@bench_app.command("load")
def bench_load(
    url: str = typer.Option("http://127.0.0.1:8000"),
    collection: str | None = typer.Option(None, help="queries come from here"),
    modes: str = typer.Option("bm25,vector,hybrid,hybrid+rerank"),
    concurrency: str = typer.Option("1,8,32"),
    duration: float = typer.Option(20.0, help="seconds per (mode, concurrency)"),
    warmup: float = typer.Option(2.0, help="seconds per run not measured"),
    api_key: str | None = typer.Option(None, envvar="SEMSEARCH_BENCH_API_KEY"),
    seed: int = typer.Option(13),
    label: str | None = typer.Option(None, help="results file suffix"),
) -> None:
    """Latency p50/p95/p99 and QPS against a running `semsearch serve`."""
    from semsearch.bench.load import run_load

    name = collection or get_settings().collection
    report = run_load(
        url,
        _collection(name),
        modes=_csv(modes),
        concurrency=_csv(concurrency, int),
        duration=duration,
        warmup=warmup,
        api_key=api_key,
        seed=seed,
        progress=typer.echo,
    )
    _save("load", label or name, report)


@bench_app.command("judge")
def bench_judge(
    name: str,
    queries: int = typer.Option(25, help="queries to judge (one Claude call each)"),
    modes: str = typer.Option("bm25,vector,hybrid"),
    seed: int = typer.Option(13),
) -> None:
    """LLM-as-judge precision@10 / nDCG@10 per mode (≤ 100 Claude calls)."""
    from semsearch.llm.judge import run_judge

    report = run_judge(
        _collection(name),
        modes=tuple(_csv(modes)),
        n_queries=queries,
        seed=seed,
        progress=typer.echo,
    )
    typer.echo(json.dumps(report["results"], indent=2))
    _save("judge", name, report)


@bench_app.command("report")
def bench_report(
    readme: Path = typer.Option(Path("README.md")),
    results: Path = typer.Option(Path("benchmarks/results")),
) -> None:
    """Regenerate the README's benchmark section from benchmarks/results/*.json."""
    from semsearch.bench.report import update_readme

    changed = update_readme(readme, results)
    typer.echo("README updated" if changed else "README already up to date")


if __name__ == "__main__":
    app()
