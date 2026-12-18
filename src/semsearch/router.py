"""Sharded search: one query fanned out to every shard, the results merged.

A shard is a collection opened in this process (``LocalShard``) or another
``semsearch serve`` reached over HTTP (``RemoteShard``). A shard map lists them
(``load_shard_map``). For each search the router:

1. asks every shard, in parallel, for each retriever's top ``depth`` chunks
   with the query's filters (``SearchEngine.retrieve``, or ``POST
   /api/retrieve`` on a remote shard);
2. waits for each shard up to that shard's timeout, and records which shards
   answered, timed out or failed, and how long each took;
3. fails the search if fewer than ``min_shards`` shards answered; otherwise
   it carries on with the shards that did, and marks the result partial;
4. merges each retriever's lists across the shards by raw score
   (``merge_by_score``): the list one collection holding every shard would
   have returned;
5. fuses (RRF), reranks, groups by document and pages exactly as
   ``SearchEngine.search`` does for one collection.

Writes go to the shard that owns each document (``sharding.shard_for``):
``upsert`` and ``delete`` split their documents by owner and write to those
shards in parallel.

Why the per-retriever lists are merged, rather than each shard's fused list:
``docs/decisions.md``.
"""

from __future__ import annotations

import os
import time
import tomllib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import httpx
from opentelemetry import context as otel_context
from opentelemetry import propagate, trace
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from semsearch.collection import Collection
from semsearch.fusion import merge_by_score, rrf
from semsearch.hits import Hit, dedupe_docs
from semsearch.observability import (
    SEARCHES,
    SHARD_REQUESTS,
    SHARD_SECONDS,
    SHARDED_SEARCHES,
    TRACER_NAME,
    Stages,
)
from semsearch.rerank import Reranker
from semsearch.search import (
    MODES,
    Retrieval,
    SearchEngine,
    SearchParams,
    SearchResult,
    embedding_model,
    load_query_embedder,
    load_query_reranker,
    rerank_hits,
    search_depth,
)
from semsearch.sharding import check_position, shard_for
from semsearch.updates import delete_documents, upsert_documents

DEFAULT_TIMEOUT_S = 2.0
DEFAULT_WRITE_TIMEOUT_S = 60.0
MAX_SHARDS = 256
# Documents per write request to a remote shard: its API takes at most 1,000.
REMOTE_WRITE_BATCH = 1000
DOCUMENT_FIELDS = ("doc_id", "title", "text", "source")


# --- the shard map ------------------------------------------------------------------ #


class ShardConfig(BaseModel):
    """One ``[[shards]]`` entry: a local ``collection`` or a remote ``url``."""

    model_config = ConfigDict(extra="forbid")

    name: str = ""
    collection: str | None = None
    url: str | None = None
    # The name of the environment variable that holds the shard's API key:
    # keys stay out of the shard map file.
    api_key_env: str | None = None
    timeout_s: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _one_target(self) -> ShardConfig:
        if (self.collection is None) == (self.url is None):
            raise ValueError("a shard needs exactly one of `collection` or `url`")
        if self.url is not None:
            if not self.url.startswith(("http://", "https://")):
                raise ValueError(f"shard url {self.url!r} must start with http(s)://")
        elif self.api_key_env:
            raise ValueError("`api_key_env` is for remote shards (`url`) only")
        return self


class ShardMap(BaseModel):
    """The shards of one sharded corpus, in routing order: ``doc_id`` hashes
    to a position in ``shards`` (``sharding.shard_for``)."""

    model_config = ConfigDict(extra="forbid")

    name: str = "shards"  # reported as the collection in search responses
    # Shards that must answer a search; fewer fails it. Default: all of them.
    min_shards: int | None = Field(default=None, ge=1)
    timeout_s: float = Field(default=DEFAULT_TIMEOUT_S, gt=0)
    write_timeout_s: float = Field(default=DEFAULT_WRITE_TIMEOUT_S, gt=0)
    shards: list[ShardConfig] = Field(min_length=1, max_length=MAX_SHARDS)

    @model_validator(mode="after")
    def _check(self) -> ShardMap:
        for position, shard in enumerate(self.shards):
            if not shard.name:
                shard.name = shard.collection or f"shard-{position}"
        names = [shard.name for shard in self.shards]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"shard names must be unique: {', '.join(duplicates)}")
        if self.min_shards is not None and self.min_shards > len(self.shards):
            raise ValueError(
                f"min_shards is {self.min_shards}, but the map lists only "
                f"{len(self.shards)} shards"
            )
        return self

    @property
    def required(self) -> int:
        return self.min_shards or len(self.shards)


def load_shard_map(spec: str | Path) -> ShardMap:
    """A shard map from a TOML file, or from an inline comma-separated list of
    collection names and ``http(s)://`` URLs (no API keys; defaults for the
    rest), e.g. ``msmarco-1m-shard-0-of-2,http://10.0.0.2:8000``."""
    text = str(spec).strip()
    path = Path(text)
    data: dict[str, Any]
    if path.suffix == ".toml" or path.is_file():
        with path.open("rb") as fh:
            data = tomllib.load(fh)
        data.setdefault("name", path.stem)
    else:
        entries = [entry.strip() for entry in text.split(",") if entry.strip()]
        data = {
            "shards": [{"url": e} if "://" in e else {"collection": e} for e in entries]
        }
    try:
        return ShardMap.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"invalid shard map: {_problems(exc)}") from None


def _problems(exc: ValidationError) -> str:
    """A validation error on one line: ``where: what`` for each problem."""
    problems = []
    for error in exc.errors(include_url=False):
        where = ".".join(str(part) for part in error["loc"])
        what = error["msg"].removeprefix("Value error, ")
        problems.append(f"{where}: {what}" if where else what)
    return "; ".join(problems)


# --- shards ------------------------------------------------------------------------- #


class Shard(Protocol):
    name: str
    kind: str
    timeout_s: float
    write_timeout_s: float

    def retrieve(self, query: str, params: SearchParams, depth: int) -> Retrieval: ...

    def upsert(self, docs: list[dict]) -> dict: ...

    def delete(self, doc_ids: list[str]) -> dict: ...

    def describe(self) -> dict: ...

    def close(self) -> None: ...


class LocalShard:
    """A collection searched in this process."""

    kind = "local"

    def __init__(
        self,
        name: str,
        engine: SearchEngine,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        write_timeout_s: float = DEFAULT_WRITE_TIMEOUT_S,
    ) -> None:
        self.name = name
        self.engine = engine
        self.timeout_s = timeout_s
        self.write_timeout_s = write_timeout_s

    def retrieve(self, query: str, params: SearchParams, depth: int) -> Retrieval:
        retrieval = self.engine.retrieve(query, params, depth=depth)
        for hits in retrieval.lists.values():
            for hit in hits:
                hit.shard = self.name
        return retrieval

    def upsert(self, docs: list[dict]) -> dict:
        result = upsert_documents(self.engine.collection, docs, self.engine.embedder)
        self.engine.refresh()
        return result

    def delete(self, doc_ids: list[str]) -> dict:
        result = delete_documents(self.engine.collection, doc_ids)
        self.engine.refresh()
        return result

    def describe(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "collection": self.engine.collection.name,
            "timeout_s": self.timeout_s,
        }

    def close(self) -> None:
        self.engine.close()


class RemoteShard:
    """Another ``semsearch serve``, reached over HTTP with its own API key."""

    kind = "remote"

    def __init__(
        self,
        name: str,
        url: str,
        *,
        api_key: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        write_timeout_s: float = DEFAULT_WRITE_TIMEOUT_S,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = name
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.write_timeout_s = write_timeout_s
        headers = {"User-Agent": "semsearch-router"}
        if api_key:
            headers["X-API-Key"] = api_key
        self.client = client or httpx.Client(
            base_url=self.url, headers=headers, transport=transport
        )

    def _post(self, path: str, body: dict, timeout: float) -> dict:
        headers: dict[str, str] = {}
        propagate.inject(headers)  # the shard's spans join the router's trace
        response = self.client.post(path, json=body, timeout=timeout, headers=headers)
        if response.status_code != 200:
            raise ShardHTTPError(response)
        return response.json()

    def retrieve(self, query: str, params: SearchParams, depth: int) -> Retrieval:
        body: dict[str, Any] = {
            "q": query,
            "mode": params.mode,
            "depth": depth,
            "nprobes": params.nprobes,
        }
        filters = params.filters
        if filters is not None:
            body.update(
                {
                    key: value
                    for key, value in filters.model_dump().items()
                    if value not in (None, [])
                }
            )
        data = self._post("/api/retrieve", body, self.timeout_s)
        lists = {
            name: [hit_from_dict(item, self.name) for item in hits]
            for name, hits in data["lists"].items()
        }
        return Retrieval(lists=lists, timings_ms=dict(data.get("timings_ms") or {}))

    def _write(self, path: str, field: str, items: list) -> dict:
        """POST ``items`` in batches the shard's API accepts; the shard's key
        must be an admin key there."""
        results = [
            self._post(
                path,
                {field: items[start : start + REMOTE_WRITE_BATCH]},
                self.write_timeout_s,
            )
            for start in range(0, len(items), REMOTE_WRITE_BATCH)
        ]
        return sum_results(results)

    def upsert(self, docs: list[dict]) -> dict:
        documents = [
            {key: doc[key] for key in DOCUMENT_FIELDS if doc.get(key) is not None}
            for doc in docs
        ]
        return self._write("/api/documents", "documents", documents)

    def delete(self, doc_ids: list[str]) -> dict:
        return self._write("/api/documents/delete", "doc_ids", doc_ids)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "url": self.url,
            "timeout_s": self.timeout_s,
        }

    def close(self) -> None:
        self.client.close()


class ShardHTTPError(RuntimeError):
    """A remote shard answered with an error status."""

    def __init__(self, response: httpx.Response) -> None:
        detail: Any = response.text[:200]
        try:
            detail = response.json().get("detail", detail)
        except ValueError:
            pass
        super().__init__(f"HTTP {response.status_code}: {detail}")
        self.status_code = response.status_code


def sum_results(results: Sequence[dict]) -> dict:
    """Write results added up: counts are summed; ``seconds`` is the longest,
    because the writes ran side by side."""
    total: dict[str, Any] = {}
    for result in results:
        for key, value in result.items():
            if isinstance(value, bool) or not isinstance(value, int | float):
                continue
            if key == "seconds":
                total[key] = max(total.get(key, 0), value)
            else:
                total[key] = total.get(key, 0) + value
    return total


def hit_from_dict(data: dict, shard: str) -> Hit:
    """A hit from a remote shard's JSON."""
    return Hit(
        chunk_id=int(data["chunk_id"]),
        doc_id=str(data["doc_id"]),
        chunk_no=int(data.get("chunk_no") or 0),
        title=str(data.get("title") or ""),
        text=str(data.get("text") or ""),
        source=str(data.get("source") or ""),
        n_words=int(data.get("n_words") or 0),
        score=float(data.get("score") or 0.0),
        ranks={str(k): int(v) for k, v in (data.get("ranks") or {}).items()},
        scores={str(k): float(v) for k, v in (data.get("scores") or {}).items()},
        shard=shard,
    )


# --- results ------------------------------------------------------------------------ #


@dataclass
class ShardCall:
    """One shard's part in one routed request: ``ok``, ``timeout`` or
    ``error``, and the milliseconds from the router's request to the answer
    (or to giving up)."""

    shard: str
    status: str
    ms: float
    value: Any = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict:
        data: dict[str, Any] = {"name": self.shard, "status": self.status}
        data["ms"] = self.ms
        if isinstance(self.value, Retrieval):
            data["timings_ms"] = self.value.timings_ms
        elif isinstance(self.value, dict):
            data["result"] = self.value
        if self.error:
            data["error"] = self.error
        return data


@dataclass
class ShardedResult(SearchResult):
    shards: list[ShardCall] = field(default_factory=list)
    partial: bool = False

    def to_dict(self) -> dict:
        return {
            **super().to_dict(),
            "partial": self.partial,
            "shards": [call.to_dict() for call in self.shards],
        }


class ShardWriteError(RuntimeError):
    """A write failed on at least one shard. Other shards may have applied
    their part: upserts and deletes are idempotent, so retry the request."""

    def __init__(self, op: str, calls: list[ShardCall]) -> None:
        failed = sum(not call.ok for call in calls)
        applied = (
            "no shard applied its part"
            if failed == len(calls)
            else "the shards that answered ok applied their part"
        )
        super().__init__(
            f"{op} failed on {failed} of {len(calls)} shards; {applied}, and "
            "retrying the whole request is safe"
        )
        self.op = op
        self.calls = calls

    def to_dict(self) -> dict:
        return {"message": str(self), "shards": [c.to_dict() for c in self.calls]}


class ShardsUnavailable(RuntimeError):
    """Fewer shards answered than the shard map requires."""

    def __init__(self, calls: list[ShardCall], required: int) -> None:
        answered = sum(call.ok for call in calls)
        super().__init__(
            f"{answered} of {len(calls)} shards answered; at least {required} "
            "must answer"
        )
        self.calls = calls
        self.required = required

    def to_dict(self) -> dict:
        return {"message": str(self), "shards": [c.to_dict() for c in self.calls]}


# --- the router --------------------------------------------------------------------- #


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)


def _describe(exc: BaseException) -> str:
    text = str(exc) or type(exc).__name__
    return text if len(text) <= 300 else text[:297] + "..."


class ShardRouter:
    """Fans searches out to its shards and merges the answers."""

    def __init__(
        self,
        shards: Sequence[Shard],
        *,
        name: str = "shards",
        min_shards: int | None = None,
        reranker: Reranker | None = None,
        workers: int = 8,
    ) -> None:
        if not shards:
            raise ValueError("a router needs at least one shard")
        self.shards = list(shards)
        self.name = name
        self.min_shards = min_shards or len(self.shards)
        if not 1 <= self.min_shards <= len(self.shards):
            raise ValueError(f"min_shards must be between 1 and {len(self.shards)}")
        self.reranker = reranker
        # Enough threads for `workers` concurrent searches to reach every shard
        # at once; a call that waits for a thread spends its own timeout.
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, workers) * len(self.shards),
            thread_name_prefix="semsearch-shard",
        )

    @property
    def vectors(self) -> bool:
        """Whether vector search is possible: every local shard has an
        embedder (a remote shard says so itself, with a 400)."""
        engines = [getattr(shard, "engine", None) for shard in self.shards]
        return all(engine is None or engine.embedder is not None for engine in engines)

    def _fan_out(
        self,
        op: str,
        jobs: Sequence[tuple[Shard, Callable[[], Any]]],
        timeout: Callable[[Shard], float],
    ) -> list[ShardCall]:
        """Run one job per shard in parallel and wait for each up to its
        timeout, counted from now. Calls come back in the order of ``jobs``.

        Each call gets a ``semsearch.shard`` span, opened here and ended when
        the router has its answer or stops waiting, so the span shows what
        the request waited for; a local shard's stage spans nest under it."""
        tracer = trace.get_tracer(TRACER_NAME)
        started = time.perf_counter()
        context = otel_context.get_current()
        pending = []
        for shard, job in jobs:
            span = tracer.start_span(
                "semsearch.shard",
                context=context,
                attributes={
                    "semsearch.shard": shard.name,
                    "semsearch.shard.kind": shard.kind,
                    "semsearch.shard.op": op,
                },
            )
            in_span = trace.set_span_in_context(span, context)
            future = self._pool.submit(self._call, shard, job, started, in_span)
            pending.append((shard, span, future))
        calls = []
        for shard, span, future in pending:
            limit = timeout(shard)
            remaining = max(0.0, started + limit - time.perf_counter())
            try:
                call = future.result(timeout=remaining)
            except FutureTimeout:
                # The call keeps its thread until it returns; only the wait ends.
                call = ShardCall(
                    shard.name,
                    "timeout",
                    _ms(started),
                    error=f"no answer within {limit:g}s",
                )
            self._record(op, call, span)
            calls.append(call)
        return calls

    def _call(
        self,
        shard: Shard,
        job: Callable[[], Any],
        started: float,
        context: otel_context.Context,
    ) -> ShardCall:
        token = otel_context.attach(context)
        try:
            value = job()
        except Exception as exc:
            trace.get_current_span().record_exception(exc)
            status = "timeout" if isinstance(exc, httpx.TimeoutException) else "error"
            return ShardCall(shard.name, status, _ms(started), error=_describe(exc))
        finally:
            otel_context.detach(token)
        return ShardCall(shard.name, "ok", _ms(started), value=value)

    @staticmethod
    def _record(op: str, call: ShardCall, span: trace.Span) -> None:
        SHARD_REQUESTS.labels(shard=call.shard, op=op, status=call.status).inc()
        SHARD_SECONDS.labels(shard=call.shard, op=op).observe(call.ms / 1000)
        span.set_attribute("semsearch.shard.status", call.status)
        if not call.ok:
            span.set_status(trace.StatusCode.ERROR, call.error)
        span.end()

    def search(self, query: str, params: SearchParams | None = None) -> ShardedResult:
        params = params or SearchParams()
        if params.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        stages = Stages()
        started = time.perf_counter()
        # Every shard returns as deep a list per retriever as one collection
        # would fetch, so the global top `depth` of each list is complete.
        depth = search_depth(params)
        with stages.stage("fanout"):
            calls = self._fan_out(
                "search",
                [(s, partial(s.retrieve, query, params, depth)) for s in self.shards],
                lambda shard: shard.timeout_s,
            )
        answered = [call for call in calls if call.ok]
        if len(answered) < self.min_shards:
            SHARDED_SEARCHES.labels(outcome="failed").inc()
            raise ShardsUnavailable(calls, self.min_shards)
        partial_result = len(answered) < len(self.shards)
        SHARDED_SEARCHES.labels(
            outcome="partial" if partial_result else "complete"
        ).inc()
        names = ("bm25", "vector") if params.mode == "hybrid" else (params.mode,)
        with stages.stage("merge"):
            lists = {
                name: merge_by_score(
                    name,
                    [call.value.lists.get(name, []) for call in answered],
                    limit=depth,
                )
                for name in names
            }
        if params.mode == "hybrid":
            with stages.stage("fuse"):
                hits = rrf(lists, k=params.rrf_k)
        else:
            hits = lists[params.mode]
        hits = rerank_hits(self.reranker, query, hits, params, stages)
        if params.group_by_doc:
            hits = dedupe_docs(hits)
        stages.timings_ms["total"] = _ms(started)
        SEARCHES.labels(mode=params.mode, rerank=str(params.rerank).lower()).inc()
        return ShardedResult(
            hits=hits[params.offset : params.offset + params.k],
            timings_ms=stages.timings_ms,
            shards=calls,
            partial=partial_result,
        )

    def owner(self, doc_id: str) -> Shard:
        """The shard that holds ``doc_id``."""
        return self.shards[shard_for(doc_id, len(self.shards))]

    def _write(self, op: str, groups: dict[int, list], method: str) -> dict:
        jobs = [
            (self.shards[i], partial(getattr(self.shards[i], method), groups[i]))
            for i in sorted(groups)
        ]
        calls = self._fan_out(op, jobs, lambda shard: shard.write_timeout_s)
        if not all(call.ok for call in calls):
            raise ShardWriteError(op, calls)
        return {
            **sum_results([call.value for call in calls]),
            "shards": {call.shard: call.value for call in calls},
        }

    def upsert(self, docs: Sequence[dict]) -> dict:
        """Upsert each document on the shard that owns its ``doc_id``; shards
        are written in parallel. Returns the summed counts and each shard's."""
        groups: dict[int, list[dict]] = {}
        for doc in docs:
            doc_id = str(doc.get("doc_id") or "").strip()
            if not doc_id:
                raise ValueError("every document needs a doc_id")
            groups.setdefault(shard_for(doc_id, len(self.shards)), []).append(doc)
        return self._write("upsert", groups, "upsert")

    def delete(self, doc_ids: Sequence[str]) -> dict:
        """Delete each document from the shard that owns it."""
        groups: dict[int, list[str]] = {}
        for doc_id in dict.fromkeys(str(d) for d in doc_ids if str(d).strip()):
            groups.setdefault(shard_for(doc_id, len(self.shards)), []).append(doc_id)
        return self._write("delete", groups, "delete")

    def info(self) -> dict:
        return {
            "name": self.name,
            "min_shards": self.min_shards,
            "shards": [shard.describe() for shard in self.shards],
        }

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        for shard in self.shards:
            shard.close()


def open_router(
    shard_map: ShardMap,
    *,
    settings=None,
    rerank: bool = False,
    with_vectors: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> ShardRouter:
    """A router over the shards of ``shard_map``. Local shards share one query
    embedder per model; the reranker runs once, in the router, on the merged
    list. ``transport`` replaces the HTTP transport of remote shards (tests)."""
    from semsearch.config import get_settings

    settings = settings or get_settings()
    count = len(shard_map.shards)
    embedders: dict[str, Any] = {}
    shards: list[Shard] = []
    try:
        for position, config in enumerate(shard_map.shards):
            timeout_s = config.timeout_s or shard_map.timeout_s
            if config.collection is not None:
                collection = Collection.open(settings.data_dir, config.collection)
                check_position(collection, position, count)
                embedder = None
                if with_vectors:
                    model = embedding_model(collection, settings)
                    if model not in embedders:
                        embedders[model] = load_query_embedder(model, settings)
                    embedder = embedders[model]
                shards.append(
                    LocalShard(
                        config.name,
                        SearchEngine(collection, embedder),
                        timeout_s=timeout_s,
                        write_timeout_s=shard_map.write_timeout_s,
                    )
                )
            else:
                api_key = None
                if config.api_key_env:
                    api_key = os.environ.get(config.api_key_env)
                    if not api_key:
                        raise ValueError(
                            f"shard {config.name}: the environment variable "
                            f"{config.api_key_env} (its API key) is not set"
                        )
                shards.append(
                    RemoteShard(
                        config.name,
                        str(config.url),
                        api_key=api_key,
                        timeout_s=timeout_s,
                        write_timeout_s=shard_map.write_timeout_s,
                        transport=transport,
                    )
                )
        reranker = load_query_reranker(settings) if rerank else None
    except BaseException:
        for shard in shards:
            shard.close()
        raise
    return ShardRouter(
        shards,
        name=shard_map.name,
        min_shards=shard_map.required,
        reranker=reranker,
        workers=settings.search_workers,
    )
