"""The HTTP API and the search UI, served by ``semsearch serve``.

- ``GET|POST /api/search``: one query; the same fields as a query string or a
  JSON body, so a search is a shareable URL or a typed request.
- ``POST /api/retrieve``: each retriever's ranked candidates, unfused; what a
  shard returns to a router (``semsearch serve --shards``).
- ``GET /api/collection``: what is downloaded, embedded and indexed.
- ``POST /api/documents`` and ``/api/documents/delete``: writes (admin keys).
- ``GET /healthz``, ``/readyz``, ``/metrics``: liveness, readiness and
  Prometheus metrics, without auth, for the orchestrator and the scraper.
- ``GET /``: the search UI.

Given a shard map (``semsearch serve --shards``, ``SEMSEARCH_SHARDS``), the
app is a router instead (``router.py``): searches fan out to every shard and
come back merged, with a ``shards`` report and a ``partial`` flag; writes go to
the shard that owns each document; ``/api/retrieve`` is not served.

Searches run on worker threads (tantivy, LanceDB and the models all block), at
most ``search_workers`` at a time and within ``request_timeout_s``, so a burst
of slow queries can neither stall the event loop nor pile up threads.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import math
import os
import re
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal

import anyio
import anyio.lowlevel
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from opentelemetry import context as otel_context
from opentelemetry import propagate, trace
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from semsearch.collection import Collection
from semsearch.config import Settings, get_settings
from semsearch.filters import Filters
from semsearch.observability import (
    INDEX_ROWS,
    RATE_LIMITED,
    REQUEST_SECONDS,
    REQUESTS,
    TRACER_NAME,
    configure_logging,
    configure_tracing,
)
from semsearch.router import (
    ShardRouter,
    ShardsUnavailable,
    ShardWriteError,
    load_shard_map,
    open_router,
)
from semsearch.search import SearchEngine, SearchParams, open_engine
from semsearch.security import (
    APIKeys,
    BodyLimitMiddleware,
    Principal,
    RateLimiter,
    presented_key,
)
from semsearch.updates import delete_documents, upsert_documents

log = logging.getLogger("semsearch.api")
access_log = logging.getLogger("semsearch.access")

STATIC = Path(__file__).parent / "static"
MAX_QUERY_CHARS = 512
MAX_K = 100
MAX_OFFSET = 1000
MAX_FILTER_VALUES = 100
MAX_DOCUMENTS = 1000
# Deepest per-retriever list /api/retrieve returns: a router asks each shard
# for max(offset + k, candidates, rerank_depth) chunks.
MAX_DEPTH = 2000

FilterValue = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)
]
DocId = Annotated[str, StringConstraints(min_length=1, max_length=256)]


def _split_values(value: Any) -> Any:
    """``"a,b"``, ``["a", "b"]`` and ``?f=a&f=b`` all become ``["a", "b"]``."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list | tuple):
        return value  # let validation reject it
    values: list[Any] = []
    for item in value:
        if isinstance(item, str):
            values.extend(v.strip() for v in item.split(",") if v.strip())
        else:
            values.append(item)
    return values


class _Filtered(BaseModel):
    """The metadata filters a search or a retrieval takes."""

    # Strip first, so a whitespace-only query fails ``min_length``; unknown
    # fields are errors, so a typo (``top_k``) isn't silently ignored.
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    source: list[FilterValue] = Field(
        default_factory=list, max_length=MAX_FILTER_VALUES
    )
    doc_id: list[FilterValue] = Field(
        default_factory=list, max_length=MAX_FILTER_VALUES
    )
    min_words: int | None = Field(default=None, ge=0)
    max_words: int | None = Field(default=None, ge=0)

    @field_validator("source", "doc_id", mode="before")
    @classmethod
    def _split(cls, value: Any) -> Any:
        return _split_values(value)

    def filters(self) -> Filters:
        return Filters(
            source=self.source,
            doc_id=self.doc_id,
            min_words=self.min_words,
            max_words=self.max_words,
        )


class SearchRequest(_Filtered):
    """The query string of ``GET /api/search`` and the body of ``POST``."""

    q: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    mode: Literal["bm25", "vector", "hybrid"] = "hybrid"
    k: int = Field(default=10, ge=1, le=MAX_K)
    offset: int = Field(default=0, ge=0, le=MAX_OFFSET)
    rerank: bool = False
    group_by_doc: bool = False
    # Unset tuning knobs fall back to the server's settings.
    candidates: int | None = Field(default=None, ge=10, le=1000)
    nprobes: int | None = Field(default=None, ge=1, le=1000)


class RetrieveRequest(_Filtered):
    """The body of ``POST /api/retrieve``: a query, its filters and how many
    chunks each retriever returns."""

    q: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    mode: Literal["bm25", "vector", "hybrid"] = "hybrid"
    depth: int = Field(default=100, ge=1, le=MAX_DEPTH)
    nprobes: int | None = Field(default=None, ge=1, le=1000)


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: DocId
    title: str = Field(default="", max_length=1024)
    text: str = Field(min_length=1)  # bounded by max_body_bytes
    source: str = Field(default="", max_length=256)


class UpsertRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    documents: list[Document] = Field(min_length=1, max_length=MAX_DOCUMENTS)


class DeleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_ids: list[DocId] = Field(min_length=1, max_length=MAX_DOCUMENTS)


def _engine_from_env(settings: Settings) -> SearchEngine:
    """What ``semsearch serve`` asked for. It passes the collection through the
    environment because uvicorn builds the app itself (``--factory``), after
    the settings were cached."""
    name = os.environ.get("SEMSEARCH_COLLECTION") or settings.collection
    rerank = os.environ.get("SEMSEARCH_SERVE_RERANK", "1") != "0"
    return open_engine(
        Collection.open(settings.data_dir, name), settings=settings, rerank=rerank
    )


def _shard_spec(settings: Settings) -> str | None:
    """The shard map ``semsearch serve`` asked for, if any. An empty
    ``SEMSEARCH_SHARDS`` in the environment means one collection, whatever
    the settings say (``serve --collection`` sets it so)."""
    value = os.environ.get("SEMSEARCH_SHARDS")
    if value is None:
        return settings.shards
    return value.strip() or None


def _router_from_env(settings: Settings, spec: str) -> ShardRouter:
    rerank = os.environ.get("SEMSEARCH_SERVE_RERANK", "1") != "0"
    return open_router(load_shard_map(spec), settings=settings, rerank=rerank)


def _record_index_rows(engine: SearchEngine) -> None:
    INDEX_ROWS.labels(index="bm25").set(engine.bm25.searcher.num_docs)
    if engine.vector is not None:
        INDEX_ROWS.labels(index="vector").set(engine.vector.table.count_rows())


def _indexes_open(engine: SearchEngine) -> bool:
    bm25_open = getattr(engine.bm25, "searcher", None) is not None
    vector_open = engine.embedder is None or engine.vector is not None
    return bm25_open and vector_open


# --- dependencies -------------------------------------------------------------


async def _caller(request: Request) -> Principal:
    """Authenticates (when keys are configured), then rate-limits, every
    ``/api`` call. Without auth, clients are told apart by IP address (run
    uvicorn with ``--proxy-headers`` behind a reverse proxy)."""
    state = request.app.state
    if state.keys.enabled:
        key = presented_key(request.headers)
        principal = state.keys.check(key)
        if principal is None:
            raise HTTPException(
                401,
                "invalid API key" if key else "missing API key",
                headers={"WWW-Authenticate": "Bearer"},
            )
    else:
        host = request.client.host if request.client else "unknown"
        principal = Principal(id=f"ip:{host}")
    wait = state.rate_limiter.acquire(principal.id)
    if wait:
        RATE_LIMITED.inc()
        raise HTTPException(
            429,
            "rate limit exceeded",
            headers={"Retry-After": str(max(1, math.ceil(wait)))},
        )
    return principal


Caller = Annotated[Principal, Depends(_caller)]


async def _admin(caller: Caller, request: Request) -> Principal:
    if not caller.admin:
        if request.app.state.keys.has_admin:
            raise HTTPException(403, "this endpoint needs an admin API key")
        # Without admin keys nobody may write, even with auth off: an open
        # write endpoint is one exposed port away from a wiped index.
        raise HTTPException(
            403,
            "document updates are disabled: no admin API key is configured "
            "(SEMSEARCH_ADMIN_API_KEYS)",
        )
    return caller


Admin = Annotated[Principal, Depends(_admin)]


async def _engine(request: Request) -> SearchEngine:
    engine = request.app.state.engine
    if engine is None:
        raise HTTPException(503, "the search engine is not loaded")
    return engine


Engine = Annotated[SearchEngine, Depends(_engine)]


async def _router(request: Request) -> ShardRouter:
    router = request.app.state.router
    if router is None:
        raise HTTPException(503, "the shard router is not loaded")
    return router


Router = Annotated[ShardRouter, Depends(_router)]


# --- handlers -----------------------------------------------------------------


def _check_capabilities(
    req: SearchRequest | RetrieveRequest, reranker: Any, vectors: bool
) -> None:
    """The engine skips a stage it can't run; the API refuses instead, so a
    caller never mistakes unreranked results for reranked ones."""
    if getattr(req, "rerank", False) and reranker is None:
        raise HTTPException(
            400,
            "rerank=true, but this server has no reranker loaded "
            "(it was started with --no-rerank)",
        )
    if req.mode != "bm25" and not vectors:
        raise HTTPException(
            400, f"mode={req.mode} needs vector search, which this server lacks"
        )


def _search_params(req: SearchRequest, settings: Settings) -> SearchParams:
    return SearchParams(
        k=req.k,
        offset=req.offset,
        mode=req.mode,
        rerank=req.rerank,
        filters=req.filters(),
        candidates=settings.candidates if req.candidates is None else req.candidates,
        rerank_depth=settings.rerank_depth,
        rrf_k=settings.rrf_k,
        nprobes=settings.nprobes if req.nprobes is None else req.nprobes,
        refine_factor=settings.refine_factor,
        group_by_doc=req.group_by_doc,
    )


async def _run_search(request: Request, func: Callable[..., Any], *args: Any) -> Any:
    """Run a search on a worker thread, within the request timeout."""
    state = request.app.state
    settings: Settings = state.settings
    try:
        with anyio.fail_after(settings.request_timeout_s):
            # Waiting for a free worker counts against the timeout, so an
            # overload sheds requests instead of queueing them without end. A
            # running search isn't abandoned: its thread would keep its CPU
            # while the slot went to the next request, and the bound on
            # concurrent searches would no longer hold.
            result = await anyio.to_thread.run_sync(
                func, *args, limiter=state.search_limiter
            )
            await anyio.lowlevel.checkpoint()  # late is still a timeout
    except TimeoutError:
        raise HTTPException(
            504, f"search timed out after {settings.request_timeout_s:g}s"
        ) from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return result


async def _search(request: Request, engine: SearchEngine, req: SearchRequest) -> dict:
    _check_capabilities(req, engine.reranker, engine.embedder is not None)
    params = _search_params(req, request.app.state.settings)
    result = await _run_search(request, engine.search, req.q, params)
    return {
        **_search_response(req, engine.collection.name, result.hits),
        **result.to_dict(),
    }


def _search_response(req: SearchRequest, collection: str, hits: list) -> dict:
    end = req.offset + req.k
    full_page = len(hits) == req.k
    return {
        "query": req.q,
        "mode": req.mode,
        "k": req.k,
        "offset": req.offset,
        "next_offset": end if full_page and end <= MAX_OFFSET else None,
        "rerank": req.rerank,
        "collection": collection,
    }


async def _retrieve(
    request: Request, engine: SearchEngine, req: RetrieveRequest
) -> dict:
    _check_capabilities(req, engine.reranker, engine.embedder is not None)
    settings: Settings = request.app.state.settings
    params = SearchParams(
        mode=req.mode,
        filters=req.filters(),
        nprobes=settings.nprobes if req.nprobes is None else req.nprobes,
        refine_factor=settings.refine_factor,
    )
    retrieval = await _run_search(
        request, partial(engine.retrieve, depth=req.depth), req.q, params
    )
    return {
        "query": req.q,
        "mode": req.mode,
        "depth": req.depth,
        "collection": engine.collection.name,
        **retrieval.to_dict(),
    }


async def _write(
    request: Request, engine: SearchEngine, update: Callable[..., dict], *args: Any
) -> dict:
    """One write at a time, off the event loop; then the engine reopens its
    indexes so the next search sees the change."""

    def run() -> dict:
        result = update(*args)
        engine.refresh()
        _record_index_rows(engine)
        return result

    async with request.app.state.write_lock:
        try:
            return await anyio.to_thread.run_sync(run)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc


async def _search_sharded(
    request: Request, router: ShardRouter, req: SearchRequest
) -> dict:
    _check_capabilities(req, router.reranker, router.vectors)
    params = _search_params(req, request.app.state.settings)
    try:
        result = await _run_search(request, router.search, req.q, params)
    except ShardsUnavailable as exc:
        # Fewer shards answered than the shard map requires: the results
        # would miss too much of the corpus to return.
        raise HTTPException(503, exc.to_dict()) from None
    return {
        **_search_response(req, router.name, result.hits),
        **result.to_dict(),
    }


async def _write_sharded(
    request: Request, update: Callable[..., dict], *args: Any
) -> dict:
    """One routed write at a time; each shard refreshes after its part."""
    async with request.app.state.write_lock:
        try:
            return await anyio.to_thread.run_sync(update, *args)
        except ShardWriteError as exc:
            raise HTTPException(502, exc.to_dict()) from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc


def _collection_routes(api: APIRouter) -> None:
    """The API over one collection."""

    @api.get("/search")
    async def search_get(
        req: Annotated[SearchRequest, Query()], engine: Engine, request: Request
    ) -> dict:
        return await _search(request, engine, req)

    @api.post("/search")
    async def search_post(req: SearchRequest, engine: Engine, request: Request) -> dict:
        return await _search(request, engine, req)

    @api.post("/retrieve")
    async def retrieve(req: RetrieveRequest, engine: Engine, request: Request) -> dict:
        return await _retrieve(request, engine, req)

    @api.get("/collection")
    def collection(engine: Engine) -> dict:
        return engine.collection.info()

    @api.post("/documents")
    async def upsert(
        body: UpsertRequest, engine: Engine, request: Request, _: Admin
    ) -> dict:
        documents = [doc.model_dump() for doc in body.documents]
        return await _write(
            request,
            engine,
            upsert_documents,
            engine.collection,
            documents,
            engine.embedder,
        )

    @api.post("/documents/delete")
    async def delete(
        body: DeleteRequest, engine: Engine, request: Request, _: Admin
    ) -> dict:
        return await _write(
            request, engine, delete_documents, engine.collection, body.doc_ids
        )


def _sharded_routes(api: APIRouter) -> None:
    """The API of a shard router: the same paths, routed across the shards."""

    @api.get("/search")
    async def search_get(
        req: Annotated[SearchRequest, Query()], router: Router, request: Request
    ) -> dict:
        return await _search_sharded(request, router, req)

    @api.post("/search")
    async def search_post(req: SearchRequest, router: Router, request: Request) -> dict:
        return await _search_sharded(request, router, req)

    @api.get("/collection")
    def collection(router: Router) -> dict:
        return router.info()

    @api.post("/documents")
    async def upsert(
        body: UpsertRequest, router: Router, request: Request, _: Admin
    ) -> dict:
        documents = [doc.model_dump() for doc in body.documents]
        return await _write_sharded(request, router.upsert, documents)

    @api.post("/documents/delete")
    async def delete(
        body: DeleteRequest, router: Router, request: Request, _: Admin
    ) -> dict:
        return await _write_sharded(request, router.delete, body.doc_ids)


def _ui_page() -> tuple[bytes, str]:
    """The search UI and a Content-Security-Policy that allows exactly its own
    inline script and style (by hash), and network calls to this origin."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")

    def hashes(tag: str) -> str:
        bodies = re.findall(rf"<{tag}>(.*?)</{tag}>", html, flags=re.S)
        return " ".join(
            "'sha256-"
            + base64.b64encode(hashlib.sha256(b.encode()).digest()).decode()
            + "'"
            for b in bodies
        )

    csp = (
        f"default-src 'none'; script-src {hashes('script')}; "
        f"style-src {hashes('style')}; connect-src 'self'; img-src 'self' data:; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )
    return html.encode(), csp


# --- middleware ---------------------------------------------------------------

_REQUEST_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
_QUIET_ROUTES = frozenset({"/healthz", "/readyz", "/metrics"})


class AccessLogMiddleware:
    """Per request: an ``X-Request-ID`` (the client's, if well formed), a
    server span that the query-stage spans nest under, the HTTP metrics, and
    one access-log line.

    Metrics are labelled by route template (``/api/search``), never by raw
    path or method, so clients can't blow up label cardinality. The template
    is known once the router has matched (it records the route in the shared
    scope); requests that never reach a route count as ``other``.

    A W3C ``traceparent`` header makes the server span a child of the
    caller's span: a shard's spans then join the trace of the shard router
    that called it.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.tracer = trace.get_tracer(TRACER_NAME)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        headers = Headers(scope=scope)
        incoming = headers.get("x-request-id", "")
        request_id = incoming if _REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex
        method = scope["method"] if scope["method"] in _METHODS else "other"
        status = 500
        responded = False

        async def send_with_id(message: Message) -> None:
            nonlocal status, responded
            if message["type"] == "http.response.start":
                status = message["status"]
                responded = True
                MutableHeaders(scope=message).append("X-Request-ID", request_id)
            await send(message)

        with self.tracer.start_as_current_span(
            method,
            context=propagate.extract(headers, context=otel_context.get_current()),
            kind=trace.SpanKind.SERVER,
            attributes={
                "http.request.method": method,
                "semsearch.request_id": request_id,
            },
        ) as span:
            try:
                await self.app(scope, receive, send_with_id)
            except Exception as exc:
                access_log.exception(
                    "unhandled error", extra={"request_id": request_id}
                )
                span.record_exception(exc)
                if responded:
                    raise
                await JSONResponse(
                    {"detail": "internal server error", "request_id": request_id},
                    status_code=500,
                )(scope, receive, send_with_id)
            finally:
                elapsed = time.perf_counter() - started
                route = getattr(scope.get("route"), "path", None) or "other"
                span.update_name(f"{method} {route}")
                span.set_attribute("http.route", route)
                span.set_attribute("http.response.status_code", status)
                if status >= 500:
                    span.set_status(trace.StatusCode.ERROR)
                REQUESTS.labels(route=route, method=method, status=str(status)).inc()
                REQUEST_SECONDS.labels(route=route, method=method).observe(elapsed)
                client = scope.get("client")
                access_log.log(
                    logging.DEBUG if route in _QUIET_ROUTES else logging.INFO,
                    "%s %s %d",
                    method,
                    scope.get("path", ""),
                    status,
                    extra={
                        "method": method,
                        "route": route,
                        "path": scope.get("path", ""),
                        "status": status,
                        "duration_ms": round(elapsed * 1000, 3),
                        "client": client[0] if client else None,
                        "request_id": request_id,
                    },
                )


# --- the app ------------------------------------------------------------------


def create_app(
    engine: SearchEngine | None = None,
    settings: Settings | None = None,
    *,
    router: ShardRouter | None = None,
) -> FastAPI:
    """The app. Pass an ``engine`` or a shard ``router`` (tests, embedding);
    otherwise one is opened at start-up from the settings and closed at
    shutdown: a router when a shard map is set, else an engine."""
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    configure_tracing(settings.trace_exporter)
    keys = APIKeys(settings.api_keys, settings.admin_api_keys)
    spec = _shard_spec(settings) if engine is None and router is None else None
    sharded = router is not None or spec is not None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = app.state
        owned = state.engine is None and state.router is None
        if owned and sharded:
            state.router = _router_from_env(settings, str(spec))
        elif owned:
            state.engine = _engine_from_env(settings)
        if state.engine is not None:
            _record_index_rows(state.engine)
        if not keys.enabled:
            log.warning(
                "no API keys configured: /api is open to anyone who can reach "
                "this port (set SEMSEARCH_API_KEYS)"
            )
        state.ready = True
        if sharded:
            log.info(
                "ready",
                extra={
                    "collection": state.router.name,
                    "rerank": state.router.reranker is not None,
                    "shards": [shard.name for shard in state.router.shards],
                },
            )
        else:
            log.info(
                "ready",
                extra={
                    "collection": state.engine.collection.name,
                    "rerank": state.engine.reranker is not None,
                },
            )
        try:
            yield
        finally:
            state.ready = False
            if owned and sharded:
                state.router.close()
                state.router = None
            elif owned:
                state.engine.close()
                state.engine = None

    app = FastAPI(
        title="semantic-search-at-scale",
        summary="Hybrid BM25 + vector search, fused with reciprocal rank fusion.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.router = router
    app.state.ready = False
    app.state.keys = keys
    app.state.rate_limiter = RateLimiter(
        settings.rate_limit_rps, settings.rate_limit_burst
    )
    app.state.search_limiter = anyio.CapacityLimiter(settings.search_workers)
    app.state.write_lock = anyio.Lock()

    api = APIRouter(prefix="/api", dependencies=[Depends(_caller)])
    if sharded:
        _sharded_routes(api)
    else:
        _collection_routes(api)
    app.include_router(api)

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    async def readyz(request: Request) -> JSONResponse:
        state = request.app.state
        if sharded:
            if not state.ready or state.router is None:
                return JSONResponse({"status": "unavailable"}, status_code=503)
            # Ready once the router is up; a remote shard that is down shows
            # in each search's `shards` report and in the shard metrics.
            return JSONResponse(
                {
                    "status": "ready",
                    "collection": state.router.name,
                    "rerank": state.router.reranker is not None,
                    "shards": len(state.router.shards),
                }
            )
        engine = state.engine
        if not state.ready or engine is None or not _indexes_open(engine):
            return JSONResponse({"status": "unavailable"}, status_code=503)
        return JSONResponse(
            {
                "status": "ready",
                "collection": engine.collection.name,
                "rerank": engine.reranker is not None,
            }
        )

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    page, csp = _ui_page()

    @app.get("/", include_in_schema=False)
    async def index() -> HTMLResponse:
        return HTMLResponse(
            page,
            headers={
                "Content-Security-Policy": csp,
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-cache",
            },
        )

    # Outermost last: the access log sees every response, CORS headers go on
    # every response (a 413 or 429 included), and the body limit is innermost.
    app.add_middleware(BodyLimitMiddleware, max_bytes=settings.max_body_bytes)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=[
                "Authorization",
                "Content-Type",
                "X-API-Key",
                "X-Request-ID",
            ],
            expose_headers=["Retry-After", "X-Request-ID"],
            max_age=600,
        )
    app.add_middleware(AccessLogMiddleware)
    return app
