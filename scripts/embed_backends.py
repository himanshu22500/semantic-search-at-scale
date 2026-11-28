"""Compare embedding backends on a fixed sample of a collection's chunks.

For each backend (sentence-transformers on the GPU in fp16, the same on the CPU,
fastembed/ONNX on the CPU) it measures passage throughput and single-query
latency, and checks that the vectors agree with the GPU ones (mean and minimum
cosine similarity). The decision to embed in bulk on the GPU and embed queries
on the CPU rests on this file's output.

    uv run python scripts/embed_backends.py msmarco-1m --sample 4096

Writes benchmarks/results/embed-backends.json.
"""

from __future__ import annotations

import argparse
import random
import statistics
import time

import numpy as np
import pyarrow.parquet as pq

from semsearch.bench.common import metadata, write_result
from semsearch.collection import Collection
from semsearch.config import get_settings
from semsearch.embed import load_embedder
from semsearch.text import embedding_input


def sample_texts(collection: Collection, n: int, seed: int) -> list[str]:
    first = collection.chunk_shard(collection.shard_names()[0])
    table = pq.read_table(first, columns=["title", "text"])
    rows = list(
        zip(
            table.column("title").to_pylist(),
            table.column("text").to_pylist(),
            strict=True,
        )
    )
    random.Random(seed).shuffle(rows)
    return [embedding_input(t, x) for t, x in rows[:n]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("collection")
    parser.add_argument("--sample", type=int, default=4096)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--backends",
        default="sentence-transformers:mps,sentence-transformers:cpu,fastembed:cpu",
    )
    args = parser.parse_args()
    settings = get_settings()
    collection = Collection.open(settings.data_dir, args.collection)
    texts = sample_texts(collection, args.sample, args.seed)
    queries = [t.split(". ", 1)[-1][:60] for t in texts[: args.queries]]

    results = []
    reference: np.ndarray | None = None
    for spec in args.backends.split(","):
        backend, device = spec.split(":")
        embedder = load_embedder(
            settings.embed_model,
            backend=backend,
            device=device,
            batch_size=args.batch_size,
            threads=args.threads,
        )
        embedder.embed_documents(texts[:256])  # warm-up: weights, kernels
        started = time.perf_counter()
        vectors = embedder.embed_documents(texts)
        seconds = time.perf_counter() - started
        latencies = []
        for query in queries:
            t0 = time.perf_counter()
            embedder.embed_queries([query])
            latencies.append((time.perf_counter() - t0) * 1000)
        row = {
            "backend": backend,
            "device": device,
            "passages": len(texts),
            "passages_per_sec": round(len(texts) / seconds, 1),
            "query_ms_p50": round(statistics.median(latencies), 2),
            "query_ms_mean": round(statistics.fmean(latencies), 2),
        }
        if reference is None:
            reference = vectors
        else:
            cosine = np.sum(reference * vectors, axis=1)
            row["cosine_vs_first_mean"] = round(float(cosine.mean()), 6)
            row["cosine_vs_first_min"] = round(float(cosine.min()), 6)
        print(row, flush=True)
        results.append(row)
        del embedder

    report = {
        "kind": "embed-backends",
        "collection": args.collection,
        "model": settings.embed_model,
        "results": results,
        "metadata": metadata(seed=args.seed, params=vars(args)),
    }
    print(f"wrote {write_result('embed-backends', args.collection, report)}")


if __name__ == "__main__":
    main()
