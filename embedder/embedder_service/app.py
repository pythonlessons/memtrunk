"""FastAPI app for the standalone embedder service.

Endpoints (the `/embed`,`/rerank`,`/healthz` request/response CONTRACT is kept
byte-identical to the earlier in-gateway sidecar so the gateway's RemoteEmbedder
/RemoteReranker keep working unchanged — this is the whole safety net):

  - POST /embed    -> {embeddings, model, dim}
  - POST /rerank   -> {scores}
  - GET  /healthz  -> {status, embedder, embedderState, reranker, rerankerEnabled, model, dim,
                       rerankerModel, version}
  - GET    /config -> {embedderOnnxBatchSize, source, ...Min, ...Max, rerankerEnabled,
                       rerankerOverride, rerankerLoaded}  (bearer-gated)
  - POST   /config -> same payload, after installing a runtime override (bearer-gated)
  - DELETE /config -> same payload, after clearing every override      (bearer-gated)
  - GET  /logs         -> {logs: [...]}            (bearer-gated)
  - GET  /logs/stream  -> SSE of live log entries  (bearer-gated; the gateway pulls this)
  - GET  /stats        -> process/cgroup/worker/inference self-report (bearer-gated)
  - GET  /metrics      -> Prometheus text exposition 0.0.4 (bearer-gated)

Model inference runs on the bounded WorkerPool (N threads sharing one ONNX model;
503 backpressure when full). `/config` is the control plane for the memory levers
that used to need an SSH + container recreate to move: it installs a process-local,
unpersisted override (`runtime_overrides.py`) that the inference read sites resolve
per call, bounded by this service's own hard ceiling. The `rerankerEnabled` override
loads the reranker model or releases it with no restart.

The embedder never loads on the event loop. Startup loads it before the service accepts
requests. If that load fails, one shared background load retries it after the cooldown.
`/healthz` and `/metrics` report the current state, start that load and do not wait for it.
`embedderState` in `/healthz` is `loaded`, `loading`, `failed` or `disabled`. A disabled
embedder starts no load. `/embed` waits for the load. Neither probe loads the reranker. Requests
that wait for the reranker share one load too. Each shared load runs on a thread of its own.

Auth mirrors the client seam — when
MEMORY_EMBEDDER_AUTH_TOKEN is set every non-healthz request must carry it as a
bearer token; unset means an open compose-internal service. `/stats` reports
cumulative counters and current gauges only — no derived rates; a later gateway
sampler persists a time series and computes every rate from consecutive
samples.
"""

from __future__ import annotations

import asyncio
import contextvars
import hmac
import json
import re
import secrets
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
from typing import Any, Generic, TypeVar

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field, StrictBool, model_validator
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import EMBEDDER_SERVICE_VERSION, sysinfo
from .config import ONNX_BATCH_SIZE_MAX, ONNX_BATCH_SIZE_MIN, get_settings
from .logging_ import bind_request_id, get_request_id, logger, reset_request_id
from .models import (
    Embedder,
    EmbedderState,
    ModelConfigError,
    Reranker,
    apply_reranker_override,
    embedder_load_state,
    get_embedder,
    get_reranker,
    is_embedder_loaded,
    is_reranker_loaded,
    loaded_reranker_model,
    reconcile_reranker,
)
from .prometheus import _PROM_CONTENT_TYPE, _MetricsRegistry
from .runtime_overrides import (
    onnx_batch_size,
    onnx_batch_size_override,
    reranker_enabled,
    reranker_override,
    reset_overrides,
    set_onnx_batch_size,
    validate_onnx_batch_size,
)
from .workers import QueueFull, WorkerPool

# Bound the batch so a misbehaving client can't queue minutes of work in one call.
_MAX_TEXTS_PER_REQUEST = 256
_MAX_DOCS_PER_RERANK = 256
_SSE_KEEPALIVE_SEC = 15.0
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def _resolve_request_id(raw: str | None) -> str:
    candidate = raw.strip() if raw else ""
    return candidate if _REQUEST_ID_RE.match(candidate) else secrets.token_hex(8)


# /stats fill-in for an op that hasn't completed a run yet (still always reported).
_EMPTY_INFERENCE_METRICS: dict[str, Any] = {
    "count": 0,
    "queueWaitMsP50": None,
    "queueWaitMsP95": None,
    "execMsP50": None,
    "execMsP95": None,
    "lastAt": None,
}


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=_MAX_TEXTS_PER_REQUEST)


class RerankRequest(BaseModel):
    query: str
    documents: list[str] = Field(min_length=1, max_length=_MAX_DOCS_PER_RERANK)


class ConfigUpdateRequest(BaseModel):
    """POST /config body: at least one field. Only the range-free type is declared
    here — the [1, 8] ceiling is enforced by `runtime_overrides.set_onnx_batch_size`,
    the single choke point every input path shares. `rerankerEnabled` is a strict
    bool, so "yes" or 1 is a 422, not a guess. An explicit `rerankerEnabled: null` clears
    the reranker override. An absent field changes nothing. No other field has a clear."""

    embedder_onnx_batch_size: int | None = Field(default=None, alias="embedderOnnxBatchSize")
    reranker_enabled: StrictBool | None = Field(
        default=None,
        alias="rerankerEnabled",
        description=(
            "true or false sets the reranker override. "
            "null clears it, so the env provider decides again."
        ),
    )

    @model_validator(mode="after")
    def _require_a_field(self) -> ConfigUpdateRequest:
        if (
            self.embedder_onnx_batch_size is None
            and "reranker_enabled" not in self.model_fields_set
        ):
            raise ValueError("send embedderOnnxBatchSize, rerankerEnabled or both")
        return self


def _require_token(authorization: str | None = Header(default=None)) -> None:
    """Bearer-token gate: enforced only when MEMORY_EMBEDDER_AUTH_TOKEN is set."""
    expected = get_settings().memory_embedder_auth_token
    if not expected:
        return
    provided = ""
    if authorization and authorization.startswith("Bearer "):
        provided = authorization.removeprefix("Bearer ")
    # compare_digest raises TypeError for non-ASCII str, so compare bytes. surrogateescape covers
    # an env value that is not UTF-8. The ASCII test stays: Starlette reads headers as latin-1, so
    # non-ASCII header bytes could otherwise match a non-ASCII configured value.
    matches = hmac.compare_digest(
        provided.encode("utf-8"), expected.encode("utf-8", "surrogateescape")
    )
    if not (provided.isascii() and matches):
        raise HTTPException(status_code=401, detail="invalid or missing bearer token")


def _config_payload() -> dict[str, Any]:
    """Current effective levers + their hard bounds, shared by GET and POST /config so
    the read and the write-ack can never report a different shape."""
    return {
        "embedderOnnxBatchSize": onnx_batch_size(),
        "source": "env" if onnx_batch_size_override() is None else "override",
        "embedderOnnxBatchSizeMin": ONNX_BATCH_SIZE_MIN,
        "embedderOnnxBatchSizeMax": ONNX_BATCH_SIZE_MAX,
        "rerankerEnabled": reranker_enabled(),
        "rerankerOverride": reranker_override(),
        "rerankerLoaded": is_reranker_loaded(),
    }


_Model = TypeVar("_Model")


def _log_load_error(role: str, task: asyncio.Task[Any]) -> None:
    """Log an error that a model factory raised. A probe starts a load and reads no result."""
    if not task.cancelled() and (exc := task.exception()):
        logger.error(f"[embedder] {role} load failed: {type(exc).__name__}: {exc}")


async def _on_own_thread(load: Callable[[], _Model]) -> _Model:
    """Run `load` on a new thread, so a full default executor cannot delay it."""
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        # run_in_executor drops the context, and the log lines of a load carry the request id.
        context = contextvars.copy_context()
        return await asyncio.get_running_loop().run_in_executor(executor, context.run, load)
    finally:
        executor.shutdown(wait=False)


class _SharedLoad(Generic[_Model]):
    """The one shared load of one model role, off the event loop.

    A task belongs to one event loop, so each app holds its own instances."""

    def __init__(self, role: str) -> None:
        self._role = role
        self._task: asyncio.Task[_Model] | None = None

    def start(self, load: Callable[[], _Model]) -> asyncio.Task[_Model]:
        """Join the load that runs, or start `load`."""
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(_on_own_thread(load))
            self._task.add_done_callback(partial(_log_load_error, self._role))
        return self._task

    async def wait(self, load: Callable[[], _Model]) -> _Model:
        # A cancelled request must not cancel the load that other requests wait for.
        return await asyncio.shield(self.start(load))


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.started_at = time.monotonic()
    settings = get_settings()
    if not settings.memory_embedder_auth_token.isascii():
        logger.warn(
            "[embedder] MEMORY_EMBEDDER_AUTH_TOKEN has a character that is not ASCII, so every "
            "guarded route refuses every request"
        )
    app.state.pool = WorkerPool(settings.embedder_workers, settings.embedder_max_queue)
    # Warm both singletons now so the first request never pays a cold ONNX load,
    # and a misconfigured model fails the container at startup (restart policy +
    # logs) instead of silently 503ing forever.
    embedder, reranker = await asyncio.to_thread(lambda: (get_embedder(), get_reranker()))
    log_fn = (
        logger.error
        if settings.memory_embedding_provider not in ("fake", "none") and embedder is None
        else logger.info
    )
    log_fn(
        f"[embedder] ready: embedder={'ok' if embedder else 'UNAVAILABLE'} "
        f"reranker={'ok' if reranker else 'unavailable' if reranker_enabled() else 'disabled'} "
        f"model={settings.memory_embedding_model} dim={settings.memory_embedding_dim} "
        f"workers={settings.embedder_workers}"
    )
    try:
        yield
    finally:
        app.state.pool.shutdown()


class _RequestTelemetryMiddleware:
    """Pure-ASGI middleware: binds X-Request-ID and records metrics without buffering SSE."""

    def __init__(self, app: ASGIApp, *, metrics: _MetricsRegistry) -> None:
        self.app = app
        self._metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        rid = _resolve_request_id(Headers(scope=scope).get("X-Request-ID"))
        method = str(scope.get("method", ""))
        token = bind_request_id(rid)
        started = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                MutableHeaders(scope=message)["X-Request-ID"] = rid
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:  # noqa: BLE001 — surface uniform 500 JSON + correlation id
            route_label = getattr(scope.get("route"), "path", None) or "unmatched"
            logger.error(
                f"[embedder] unhandled {method} {route_label} rid={rid}: {type(exc).__name__}",
                exc_info=True,
            )
            if response_started:
                raise
            response = JSONResponse(
                {"detail": "internal server error"},
                status_code=500,
                headers={"X-Request-ID": rid},
            )
            await response(scope, receive, send)
        finally:
            duration = time.perf_counter() - started
            route_label = getattr(scope.get("route"), "path", None) or "unmatched"
            self._metrics.observe_http(method, route_label, status_code, duration)
            reset_request_id(token)


def create_app() -> FastAPI:
    app = FastAPI(title="memtrunk-embedder", docs_url=None, redoc_url=None, lifespan=_lifespan)
    metrics = _MetricsRegistry()
    app.state.metrics = metrics
    app.add_middleware(_RequestTelemetryMiddleware, metrics=metrics)
    embedder_load: _SharedLoad[Embedder | None] = _SharedLoad("embedder")
    reranker_load: _SharedLoad[Reranker | None] = _SharedLoad("reranker")

    def probe_embedder() -> EmbedderState:
        """The state for a probe. Start the load if the model can still come, and do not wait."""
        # Read before the start, so a probe after a failed load still reports the failure.
        state = embedder_load_state()
        if state in ("loading", "failed"):
            embedder_load.start(get_embedder)
        return state

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        settings = get_settings()
        state = probe_embedder()
        embedder_ok = state == "loaded"
        return {
            "status": "ok" if embedder_ok else "degraded",
            "embedder": embedder_ok,
            "embedderState": state,
            "reranker": is_reranker_loaded(),
            "rerankerEnabled": reranker_enabled(),
            "model": settings.memory_embedding_model,
            "dim": settings.memory_embedding_dim,
            "rerankerModel": loaded_reranker_model(),
            "version": EMBEDDER_SERVICE_VERSION,
        }

    @app.post("/embed", dependencies=[Depends(_require_token)])
    async def embed(body: EmbedRequest, request: Request) -> dict[str, Any]:
        # A loaded model returns at once, without the model lock.
        embedder = (
            get_embedder() if is_embedder_loaded() else await embedder_load.wait(get_embedder)
        )
        if embedder is None:
            raise HTTPException(status_code=503, detail="embedder unavailable")
        try:
            embeddings = await request.app.state.pool.run(
                embedder.embed_documents, body.texts, op="embed"
            )
        except QueueFull:
            metrics.inc_queue_full("embed")
            logger.warn(
                f"[embedder] embed queue full rid={get_request_id()} batch={len(body.texts)}"
            )
            raise HTTPException(status_code=503, detail="embedder busy") from None
        except Exception as exc:  # noqa: BLE001 — surface as 500, client is fail-open
            logger.error(
                f"[embedder] embed failed rid={get_request_id()} batch={len(body.texts)}: {exc}",
                exc_info=True,
            )
            raise HTTPException(status_code=500, detail="embed failed") from exc
        settings = get_settings()
        return {
            "embeddings": embeddings,
            "model": settings.memory_embedding_model,
            "dim": settings.memory_embedding_dim,
        }

    @app.post("/rerank", dependencies=[Depends(_require_token)])
    async def rerank(body: RerankRequest, request: Request) -> dict[str, Any]:
        # A load or a retry takes the model lock. Run it off the event loop unless the
        # model is already loaded, so a slow load never stalls the other routes.
        reranker = None
        if is_reranker_loaded():
            reranker = get_reranker()
        elif reranker_enabled():
            reranker = await reranker_load.wait(get_reranker)
        if reranker is None:
            raise HTTPException(status_code=503, detail="reranker unavailable")
        try:
            scores = await request.app.state.pool.run(
                reranker.rerank, body.query, body.documents, op="rerank"
            )
        except QueueFull:
            metrics.inc_queue_full("rerank")
            logger.warn(
                f"[embedder] rerank queue full rid={get_request_id()} docs={len(body.documents)}"
            )
            raise HTTPException(status_code=503, detail="embedder busy") from None
        except Exception as exc:  # noqa: BLE001
            logger.error(
                f"[embedder] rerank failed rid={get_request_id()} docs={len(body.documents)}: {exc}",
                exc_info=True,
            )
            raise HTTPException(status_code=500, detail="rerank failed") from exc
        return {"scores": [float(score) for score in scores]}

    @app.get("/config", dependencies=[Depends(_require_token)])
    async def read_config() -> dict[str, Any]:
        return _config_payload()

    @app.post("/config", dependencies=[Depends(_require_token)])
    async def update_config(body: ConfigUpdateRequest) -> dict[str, Any]:
        """Install runtime overrides. The ONNX sub-batch size is live from the next
        /embed on, no restart. The value is validated HERE against this service's own
        ceiling; a caller's claimed bound is never trusted (the service is decoupled,
        so gateway-side config discipline cannot be assumed). `rerankerEnabled` loads or
        releases the reranker model off the event loop before the response. An explicit
        null clears the reranker override and follows the env provider. A failed
        load is fail-open: the response is a 200 with `rerankerLoaded` false. A 422
        changes nothing: the batch size is checked first, the reranker step undoes
        itself on a refusal, and the batch size is stored last."""
        if body.embedder_onnx_batch_size is not None:
            try:
                validate_onnx_batch_size(body.embedder_onnx_batch_size)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        if "reranker_enabled" in body.model_fields_set:
            try:
                await asyncio.to_thread(apply_reranker_override, body.reranker_enabled)
            except ModelConfigError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            logger.info(
                "[embedder] reranker override cleared"
                if body.reranker_enabled is None
                else f"[embedder] reranker override set to {body.reranker_enabled}"
            )
        if body.embedder_onnx_batch_size is not None:
            set_onnx_batch_size(body.embedder_onnx_batch_size)
            logger.info(f"[embedder] onnx batch size override set to {onnx_batch_size()}")
        return _config_payload()

    @app.delete("/config", dependencies=[Depends(_require_token)])
    async def clear_config() -> dict[str, Any]:
        """Drop every runtime override so the env-derived `Settings` values take over
        again. This is the ONLY way back to the deployed default — a caller cannot post
        it instead, since it does not know this container's env and a wrong guess would
        silently replace the real one. Idempotent: clearing nothing is still a 200,
        because "already on the env value" is the requested state, not an error."""
        reset_overrides()
        await asyncio.to_thread(reconcile_reranker)
        logger.info(f"[embedder] overrides cleared, onnx batch size back to {onnx_batch_size()}")
        return _config_payload()

    @app.get("/logs", dependencies=[Depends(_require_token)])
    async def logs() -> dict[str, Any]:
        return {"logs": logger.get_history()}

    @app.get("/logs/stream", dependencies=[Depends(_require_token)])
    async def logs_stream() -> StreamingResponse:
        async def gen() -> AsyncIterator[str]:
            q = logger.subscribe()
            try:
                for entry in logger.get_history():
                    yield f"data: {json.dumps(entry)}\n\n"
                while True:
                    try:
                        entry = await asyncio.wait_for(q.get(), timeout=_SSE_KEEPALIVE_SEC)
                        yield f"data: {json.dumps(entry)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                logger.unsubscribe(q)

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/stats", dependencies=[Depends(_require_token)])
    async def stats(request: Request) -> dict[str, Any]:
        """Self-report for a future gateway sampler: cumulative counters and
        current gauges only — every rate is derived later, from consecutive
        samples, not here."""
        settings = get_settings()
        pool = request.app.state.pool
        op_metrics = pool.metrics()
        return {
            "uptimeSec": time.monotonic() - request.app.state.started_at,
            "process": sysinfo.read_process(),
            "cgroup": sysinfo.read_cgroup(),
            "workers": pool.stats(),
            "inference": {
                op: op_metrics.get(op, _EMPTY_INFERENCE_METRICS) for op in ("embed", "rerank")
            },
            "config": {
                "workers": settings.embedder_workers,
                "maxQueue": settings.embedder_max_queue,
                "onnxThreads": settings.memory_onnx_threads,
                "onnxCuda": settings.memory_onnx_cuda,
            },
            "model": {
                "embedding": settings.memory_embedding_model,
                "embeddingDim": settings.memory_embedding_dim,
                "reranker": loaded_reranker_model(),
            },
        }

    @app.get("/metrics", dependencies=[Depends(_require_token)])
    async def metrics_endpoint() -> PlainTextResponse:
        body = metrics.render(
            embedder_ready=probe_embedder() == "loaded",
            reranker_ready=is_reranker_loaded(),
        )
        return PlainTextResponse(body, media_type=_PROM_CONTENT_TYPE)

    return app
