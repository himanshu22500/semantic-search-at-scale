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
    backend: str = typer.Option(None, help="sentence-transformers | fastembed | hash"),
    model: str = typer.Option(None, help="embedding model (default from settings)"),
    batch_size: int = typer.Option(None, help="embedding batch size"),
    max_rate: float = typer.Option(0.0, help="throttle: max chunks/s (0 = no cap)"),
    limit_shards: int = typer.Option(None, help="stop after this many new shards"),
    force: bool = typer.Option(False, help="re-chunk and re-embed from scratch"),
) -> None:
    """Normalise, chunk and embed a collection, in resumable shards."""
    from semsearch.embed import load_embedder
    from semsearch.ingest import embed, prepare

    settings = get_settings()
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
    index_type: str = typer.Option(None, help="IVF_PQ | IVF_HNSW_SQ | IVF_SQ | ..."),
    partitions: int = typer.Option(None, help="IVF partitions (default √n)"),
    sub_vectors: int = typer.Option(None, help="PQ sub-vectors (default dim/8)"),
    vector: bool = typer.Option(True, help="build the vector index"),
    bm25: bool = typer.Option(True, help="build the BM25 index"),
) -> None:
    """Build the vector (LanceDB) and keyword (tantivy BM25) indexes."""
    from semsearch import bm25 as bm25_index
    from semsearch import vector_index

    collection = _collection(name)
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
def build(name: str, max_rate: float = typer.Option(0.0)) -> None:
    """download + ingest + index, skipping what's already done."""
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
    )
    index(
        name,
        index_type=None,
        partitions=None,
        sub_vectors=None,
        vector=True,
        bm25=True,
    )


@app.command()
def search(
    name: str,
    query: str,
    mode: str = typer.Option("hybrid", help="bm25 | vector | hybrid"),
    k: int = typer.Option(10),
    rerank: bool = typer.Option(False, help="cross-encoder rerank of the top 50"),
    source: str = typer.Option(None, help="filter: comma-separated sources"),
    min_words: int = typer.Option(None),
    max_words: int = typer.Option(None),
    rewrite: bool = typer.Option(False, help="rewrite the query with Claude first"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Search a collection from the terminal."""
    from semsearch.filters import Filters
    from semsearch.search import SearchParams, open_engine

    settings = get_settings()
    if rewrite:
        from semsearch.llm.rewrite import rewrite_query

        query = rewrite_query(query, settings=settings)
        typer.echo(f"rewritten: {query}", err=True)
    engine = open_engine(_collection(name), rerank=rerank, with_vectors=mode != "bm25")
    result = engine.search(
        query,
        SearchParams(
            k=k,
            mode=mode,
            rerank=rerank,
            filters=Filters(source=source, min_words=min_words, max_words=max_words),
            candidates=settings.candidates,
            rerank_depth=settings.rerank_depth,
            rrf_k=settings.rrf_k,
            nprobes=settings.nprobes,
            refine_factor=settings.refine_factor,
        ),
    )
    if as_json:
        typer.echo(json.dumps(result.to_dict(), indent=2))
        return
    for i, hit in enumerate(result.hits, start=1):
        text = hit.text if len(hit.text) < 160 else hit.text[:157] + "..."
        typer.echo(f"{i:>2}. [{hit.doc_id}] {hit.score:.4f} {hit.ranks}\n    {text}")
    typer.echo(f"timings (ms): {result.timings_ms}")


@app.command()
def info(name: str) -> None:
    """Show what's been downloaded, embedded and indexed for a collection."""
    typer.echo(json.dumps(_collection(name).info(), indent=2, default=str))


@app.command()
def serve(
    collection: str = typer.Option(None, help="collection to serve"),
    host: str = typer.Option(None),
    port: int = typer.Option(None),
    rerank: bool = typer.Option(True, help="load the cross-encoder at start-up"),
    workers: int = typer.Option(1),
) -> None:
    """Run the FastAPI search API and the web demo."""
    import os

    import uvicorn

    settings = get_settings()
    os.environ["SEMSEARCH_COLLECTION"] = collection or settings.collection
    os.environ["SEMSEARCH_SERVE_RERANK"] = "1" if rerank else "0"
    uvicorn.run(
        "semsearch.api:create_app",
        factory=True,
        host=host or settings.host,
        port=port or settings.port,
        workers=workers,
        log_level="warning",
    )


def _results_path(kind: str, name: str) -> Path:
    path = Path("benchmarks/results") / f"{kind}-{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@bench_app.command("ingest")
def bench_ingest(name: str) -> None:
    """Record ingestion throughput from the collection's ingest manifests."""
    from semsearch.bench.ingest import ingest_report

    report = ingest_report(_collection(name))
    path = _results_path("ingest", name)
    path.write_text(json.dumps(report, indent=2) + "\n")
    typer.echo(json.dumps(report["summary"], indent=2))
    typer.echo(f"wrote {path}")


@bench_app.command("relevance")
def bench_relevance(
    name: str,
    modes: str = typer.Option("bm25,vector,hybrid,hybrid+rerank"),
    max_queries: int = typer.Option(None, help="evaluate only the first N queries"),
) -> None:
    """nDCG@10 / recall@100 / MRR@10 on the collection's qrels, per mode."""
    from semsearch.bench.relevance import run_relevance

    report = run_relevance(
        _collection(name),
        modes=[m.strip() for m in modes.split(",") if m.strip()],
        max_queries=max_queries,
        progress=typer.echo,
    )
    path = _results_path("relevance", name)
    path.write_text(json.dumps(report, indent=2) + "\n")
    typer.echo(json.dumps(report["results"], indent=2))
    typer.echo(f"wrote {path}")


@bench_app.command("recall")
def bench_recall(
    name: str,
    queries: int = typer.Option(500, help="sample size"),
    nprobes: str = typer.Option("5,10,20,40", help="nprobes values to sweep"),
    refine: str = typer.Option("1,4", help="refine_factor values to sweep"),
) -> None:
    """ANN recall@10 against exact brute-force search, and its latency."""
    from semsearch.bench.recall import run_recall

    report = run_recall(
        _collection(name),
        n_queries=queries,
        nprobes=[int(x) for x in nprobes.split(",")],
        refine=[int(x) for x in refine.split(",")],
        progress=typer.echo,
    )
    path = _results_path("recall", name)
    path.write_text(json.dumps(report, indent=2) + "\n")
    typer.echo(json.dumps(report["results"], indent=2))
    typer.echo(f"wrote {path}")


@bench_app.command("load")
def bench_load(
    url: str = typer.Option("http://127.0.0.1:8000"),
    collection: str = typer.Option(None, help="queries come from this collection"),
    modes: str = typer.Option("bm25,vector,hybrid,hybrid+rerank"),
    concurrency: str = typer.Option("1,8,32"),
    duration: float = typer.Option(20.0, help="seconds per (mode, concurrency)"),
    label: str = typer.Option(None, help="results file suffix"),
) -> None:
    """Latency p50/p95/p99 and QPS against a running `semsearch serve`."""
    from semsearch.bench.load import run_load

    name = collection or get_settings().collection
    report = run_load(
        url,
        _collection(name),
        modes=[m.strip() for m in modes.split(",") if m.strip()],
        concurrency=[int(c) for c in concurrency.split(",")],
        duration=duration,
        progress=typer.echo,
    )
    path = _results_path("load", label or name)
    path.write_text(json.dumps(report, indent=2) + "\n")
    typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
