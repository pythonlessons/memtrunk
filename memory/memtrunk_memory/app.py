"""The standalone memory service: one FastAPI application, one process, one database.

``create_app`` serves ``GET /healthz`` (open), ``GET /metrics`` and every ``/v1`` route behind a
bearer credential, and ``POST /mcp`` for callers holding a service API key. Which halves a process
runs is its ``MEMORY_ROLE``: ``api`` serves the routes, ``worker`` runs the background workers
(a worker process still binds ``/healthz`` and ``/metrics`` so its container can be probed), ``all``
does both. Workers run only under the singleton advisory lock on memory's own database, so a
second worker set refuses to boot instead of double-running enrichment and consolidation.

The ``/v1`` surface, all of it authenticated by a gateway bearer token (``auth.py``):

- ``recall``, ``live-sessions``, ``hop``, ``ingest``: the wire in ``shared/memory_service_wire``;
  ``ingest`` also accepts a service API key, which fixes the user to the key's owner.
- ``capture``, ``capture/excerpts``, ``docs/sync``: the inbox push, the tool-excerpt push and the
  document sync. The excerpt push stores nothing unless an extension registers ``capture_excerpts``.
- ``principals``, ``policy``, ``project-sources``: the identity mirror, the gateway-owned policy and
  the submodule sources a gateway session observed, written by the gateway and committed here.
- ``events``: the alert outbox the gateway drains and acks.
- ``admin/*``: every operation in ``ADMIN_OPERATIONS`` plus the observability snapshot and a few
  ``meta`` reads. The caller is a ``MemoryActor`` in the ``X-Memory-Actor`` header (JSON), or in an
  ``{"actor": ..., "body": ...}`` envelope when no header is sent. A JSON operation answers
  ``{"result", "audit"}``; a binary or stream one carries its audit rows in ``X-Memory-Audit``.
"""

from __future__ import annotations

import json
import secrets
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Any, Final, TypeVar

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ValidationError
from sqlalchemy.exc import IntegrityError
from starlette.background import BackgroundTask
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__, mcp_server, service_workers
from .admin.envelope import AuditEvent, MemoryActor, MemoryAdminError
from .admin.registry import ADMIN_OPERATIONS, AdminOp, admin_binary, admin_call, admin_stream
from .admin.settings import cancel_reranker_pushes
from .api import (
    MEMORY_PURGE_TABLES,
    MEMORY_SUMMARIZER_TASKS,
    SUPPORTED_SUMMARIZER_PROVIDERS,
    DirectIngestConsentError,
    DirectIngestValidationError,
    HopServiceRequest,
    IngestServiceRequest,
    LiveSessionsServiceRequest,
    RecallServiceRequest,
    ack_memory_events,
    aclose_memory_http_clients,
    acquire_memory_worker_lock,
    ashutdown_recall_executor,
    capture_turns,
    delete_principal,
    delete_principal_org,
    dispose_memory_engine,
    drain_recall_pending_writes,
    effective_dedup_candidate_floor,
    effective_semantic_duplicate_ceiling,
    endpoint_key_storage_configured,
    ensure_gateway_policy_loaded,
    ensure_knobs_loaded,
    execute_service_hop,
    execute_service_ingest,
    execute_service_live_sessions,
    execute_service_recall,
    get_memory_sessionmaker,
    init_memory_engine,
    known_source_keys_by_project,
    list_unacked_memory_events,
    llm_endpoint_status,
    memory_env_settings,
    memory_observability,
    memory_pending_endpoint_rows,
    memory_settings_snapshot,
    memory_store_endpoint,
    memory_worker_labels,
    prune_principals,
    refresh_gateway_policy,
    register_enrichment_wake,
    release_memory_worker_lock,
    render_memory_metrics,
    seal_legacy_endpoint_keys,
    snapshot_memory_heartbeats,
    start_agent_report,
    start_memory_consolidation,
    start_memory_enrichment,
    start_memory_injection_signal_scan,
    start_memory_invalidation_listener,
    start_spend_buffering,
    stop_agent_report,
    stop_memory_consolidation,
    stop_memory_enrichment,
    stop_memory_injection_signal_scan,
    stop_memory_invalidation_listener,
    stop_spend_buffering,
    sync_docs,
    upsert_gateway_policy,
    upsert_principal,
    upsert_principal_org,
    upsert_project_source_declaration,
)
from .auth import USER_HEADER, Caller, ingest_caller, mcp_caller, require_service_token
from .observability import recall_totals
from .roles import runs_workers, serves_api
from .service_wire import (
    AckBody,
    CaptureBody,
    CaptureExcerptsBody,
    DocSyncBody,
    OrgBody,
    PolicyBody,
    PrincipalBody,
    ProjectSourceDeclarationBody,
    PruneBody,
    event_to_wire,
)
from .shared import extensions
from .shared.capture import CaptureExcerptsResult
from .shared.memory_service_wire import REQUEST_ID_HEADER
from .shared.platform.logs import logger, safe_exc_text
from .shared.platform.metrics import record_memory_http_request
from .shared.process import mark_standalone_service
from .shared.request_context import bind_request_id, reset_request_id
from .shared.selection_health import selection_block

ACTOR_HEADER: Final = "X-Memory-Actor"
AUDIT_HEADER: Final = "X-Memory-Audit"
AUDIT_HEADER_MAX_BYTES: Final = 4096
_MAX_REQUEST_ID_LEN: Final = 128

_T = TypeVar("_T")

_WORKERS: Final[tuple[tuple[Callable[[], Any], Callable[[], Any]], ...]] = (
    (start_agent_report, stop_agent_report),
    (start_memory_enrichment, stop_memory_enrichment),
    (start_memory_consolidation, stop_memory_consolidation),
    (start_memory_injection_signal_scan, stop_memory_injection_signal_scan),
    (service_workers.start_injection_event_sweep, service_workers.stop_injection_event_sweep),
    (service_workers.start_embedder_health_sampler, service_workers.stop_embedder_health_sampler),
)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    extensions.run_config_validators()
    role = memory_env_settings().memory_role  # an invalid MEMORY_* value stops boot here
    async with AsyncExitStack() as stack:
        mark_standalone_service(True)
        stack.callback(mark_standalone_service, False)
        await init_memory_engine()
        stack.push_async_callback(dispose_memory_engine)
        stack.push_async_callback(aclose_memory_http_clients)
        stack.push_async_callback(ashutdown_recall_executor)
        stack.push_async_callback(drain_recall_pending_writes)
        stack.push_async_callback(cancel_reranker_pushes)
        # Endpoint keys are memory-owned: seal any legacy plaintext before serving.
        await seal_legacy_endpoint_keys(get_memory_sessionmaker())
        # Warm the settings caches BEFORE serving: recall's gates resolve through them, and a
        # cold read serves the gate keys closed.
        try:
            await ensure_knobs_loaded()
            await ensure_gateway_policy_loaded()
        except Exception as exc:  # noqa: BLE001
            # A cold cache serves code defaults with the gate keys closed, not boot.
            logger.warn(f"Memory service settings warmup failed: {exc}", exc_info=True)
        register_enrichment_wake()
        start_memory_invalidation_listener()
        stack.push_async_callback(stop_memory_invalidation_listener)
        service_workers.start_embedder_dim_probe()
        stack.push_async_callback(service_workers.stop_embedder_dim_probe)
        # Every role that serves a recall counts it, so every role flushes. The stop runs before
        # the engine disposal above, because the final flush needs the engine.
        recall_totals.start_flush(get_memory_sessionmaker())
        stack.push_async_callback(recall_totals.stop_flush)
        if runs_workers(role):
            await acquire_memory_worker_lock()
            stack.push_async_callback(release_memory_worker_lock)
            # Pushed before the workers, so it runs after every worker stop and before the
            # engine disposal: the final flush needs the engine, and no worker may charge later.
            start_spend_buffering(get_memory_sessionmaker())
            stack.push_async_callback(stop_spend_buffering)
            extra = ((start, stop) for _name, start, stop in extensions.get_workers())
            for start, stop in (*_WORKERS, *extra):
                start()
                stack.push_async_callback(stop)
        yield


async def _json_body(request: Request) -> Any:
    try:
        return await request.json()
    except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError are both ValueErrors
        raise HTTPException(status_code=422, detail="request body must be valid JSON") from exc


def _decode(from_wire: Callable[[Any], _T], payload: Any) -> _T:
    """Decode *payload* through *from_wire*; a malformed or incomplete one is a 422."""
    try:
        return from_wire(payload)
    except ValueError as exc:  # WireFormatError is a ValueError
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _parse_wire(request: Request, from_wire: Callable[[Any], _T]) -> _T:
    return _decode(from_wire, await _json_body(request))


def _validation_detail(exc: ValidationError) -> list[Any]:
    return list(exc.errors(include_url=False, include_context=False, include_input=False))


def _audit_wire(events: tuple[AuditEvent, ...]) -> list[dict[str, Any]]:
    return [asdict(event) for event in events]


def _audit_header(events: tuple[AuditEvent, ...]) -> dict[str, str]:
    encoded = json.dumps(_audit_wire(events), separators=(",", ":"), ensure_ascii=True)
    if len(encoded) > AUDIT_HEADER_MAX_BYTES:
        raise HTTPException(status_code=500, detail="audit metadata exceeds its header bound")
    return {AUDIT_HEADER: encoded}


async def _admin_inputs(request: Request, op: AdminOp) -> tuple[MemoryActor, Any]:
    """The actor, and the operation's body, from the header form or the envelope form."""
    header = request.headers.get(ACTOR_HEADER)
    if header is not None:
        try:
            actor_data = json.loads(header)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"{ACTOR_HEADER} must be JSON") from exc
        body = await _json_body(request) if op.request_model is not None else None
    else:
        envelope = await _json_body(request)
        if not isinstance(envelope, dict) or "actor" not in envelope:
            raise HTTPException(
                status_code=422, detail=f"send the actor in {ACTOR_HEADER} or an envelope"
            )
        actor_data, body = envelope["actor"], envelope.get("body")
    try:
        return MemoryActor.model_validate(actor_data), body
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=_validation_detail(exc)) from exc


def _admin_endpoint(op: AdminOp) -> Callable[[Request], Any]:
    async def endpoint(request: Request) -> Response:
        actor, body = await _admin_inputs(request, op)
        path, query = dict(request.path_params), dict(request.query_params)
        try:
            match op.kind:
                case "json":
                    result = await admin_call(op.op_id, actor, path=path, query=query, body=body)
                    return JSONResponse({"result": result.body, "audit": _audit_wire(result.audit)})
                case "binary":
                    binary = await admin_binary(op.op_id, actor, path=path, query=query, body=body)
                    return Response(
                        binary.body,
                        media_type=binary.media_type,
                        headers={**binary.headers, **_audit_header(binary.audit)},
                    )
                case _:
                    stream = await admin_stream(op.op_id, actor, path=path, query=query, body=body)
                    try:
                        headers = {**stream.headers, **_audit_header(stream.audit)}
                    except BaseException:
                        if stream.release is not None:
                            stream.release()
                        raise
                    return StreamingResponse(
                        stream.chunks,
                        media_type=stream.media_type,
                        headers=headers,
                        background=None
                        if stream.release is None
                        else BackgroundTask(stream.release),
                    )
        except MemoryAdminError as exc:
            raise HTTPException(exc.status_code, exc.detail, exc.headers) from exc

    endpoint.__name__ = op.op_id.replace(".", "_")
    return endpoint


class _StoreEndpointBody(BaseModel):
    user_id: str
    task: str
    candidate_id: str
    provider: str
    base_url: str | None
    api_key: str


def _admin_router() -> APIRouter:
    router = APIRouter(prefix="/v1/admin", dependencies=[Depends(require_service_token)])

    @router.get("/observability/snapshot")
    async def observability_snapshot() -> dict[str, Any]:
        return asdict(await memory_observability())

    @router.get("/meta/settings-snapshot")
    async def settings_snapshot() -> dict[str, Any]:
        return memory_settings_snapshot()

    @router.get("/meta/dedup-thresholds")
    async def dedup_thresholds() -> dict[str, float]:
        return {
            "candidateFloor": effective_dedup_candidate_floor(),
            "semanticDuplicateCeiling": effective_semantic_duplicate_ceiling(),
        }

    @router.get("/meta/purge-tables")
    async def purge_tables() -> dict[str, list[str]]:
        return {"tables": list(MEMORY_PURGE_TABLES)}

    @router.get("/meta/summarizer-meta")
    async def summarizer_meta() -> dict[str, Any]:
        return {
            "tasks": list(MEMORY_SUMMARIZER_TASKS),
            "providers": sorted(SUPPORTED_SUMMARIZER_PROVIDERS),
            "endpointKeyStorageConfigured": endpoint_key_storage_configured(),
        }

    @router.get("/meta/worker-labels")
    async def worker_labels() -> dict[str, Any]:
        labels = memory_worker_labels()
        return {"roleLabels": sorted(labels.role_labels), "watchdogLabel": labels.watchdog_label}

    @router.get("/meta/pending-endpoints")
    async def pending_endpoints() -> dict[str, Any]:
        return {"rows": await memory_pending_endpoint_rows()}

    @router.post("/meta/store-endpoint")
    async def store_endpoint(body: _StoreEndpointBody) -> dict[str, bool]:
        return {"stored": await memory_store_endpoint(**body.model_dump())}

    for op in ADMIN_OPERATIONS.values():
        router.add_api_route(
            op.path.removeprefix("/v1/admin"),
            _admin_endpoint(op),
            methods=[op.method.upper()],
            include_in_schema=False,
        )
    return router


def _v1_router() -> APIRouter:
    router = APIRouter(prefix="/v1", dependencies=[Depends(require_service_token)])

    @router.post("/recall")
    async def recall(request: Request) -> dict[str, Any]:
        req = await _parse_wire(request, RecallServiceRequest.from_wire_dict)
        return (await execute_service_recall(req)).to_wire_dict()

    @router.post("/live-sessions")
    async def live_sessions(request: Request) -> dict[str, Any]:
        req = await _parse_wire(request, LiveSessionsServiceRequest.from_wire_dict)
        return (await execute_service_live_sessions(req)).to_wire_dict()

    @router.post("/hop")
    async def hop(request: Request) -> dict[str, Any]:
        req = await _parse_wire(request, HopServiceRequest.from_wire_dict)
        return (await execute_service_hop(req)).to_wire_dict()

    @router.post("/capture")
    async def capture(body: CaptureBody) -> dict[str, int]:
        if (result := await capture_turns([turn.to_turn() for turn in body.turns])) is None:
            raise HTTPException(status_code=503, detail="capture failed; retry the same turns")
        return {
            "accepted": result.accepted,
            "duplicates": result.duplicates,
            "rejected": result.rejected,
        }

    @router.post("/capture/excerpts")
    async def capture_excerpts(body: CaptureExcerptsBody) -> dict[str, Any]:
        capture = extensions.get_capture_excerpts()
        result = (
            await capture([item.to_excerpt() for item in body.excerpts])
            if capture
            else CaptureExcerptsResult(0)
        )
        return {"accepted": result.accepted, "dropped": result.dropped}

    @router.post("/docs/sync")
    async def docs_sync(body: DocSyncBody) -> dict[str, int]:
        if (result := await sync_docs([row.to_row() for row in body.rows])) is None:
            raise HTTPException(status_code=503, detail="document sync failed; retry the batch")
        return {"applied": result.applied, "unchanged": result.unchanged, "failed": result.failed}

    @router.put("/principals/orgs/{org_id}")
    async def put_org(org_id: str, body: OrgBody) -> dict[str, bool]:
        async with get_memory_sessionmaker()() as session, session.begin():
            return {"changed": await upsert_principal_org(session, body.to_snapshot(org_id))}

    @router.delete("/principals/orgs/{org_id}")
    async def delete_org(org_id: str) -> dict[str, bool]:
        async with get_memory_sessionmaker()() as session, session.begin():
            await delete_principal_org(session, org_id)
        return {"deleted": True}

    @router.post("/principals/prune")
    async def prune(body: PruneBody) -> dict[str, int]:
        async with get_memory_sessionmaker()() as session, session.begin():
            removed = await prune_principals(session, user_ids=body.user_ids, org_ids=body.org_ids)
        return {"removed": removed}

    @router.put("/principals/{user_id}")
    async def put_principal(user_id: str, body: PrincipalBody) -> dict[str, bool]:
        if body.userId not in (None, user_id):
            raise HTTPException(status_code=422, detail="body userId differs from the path")
        async with get_memory_sessionmaker()() as session, session.begin():
            return {"changed": await upsert_principal(session, body.to_snapshot(user_id))}

    @router.delete("/principals/{user_id}")
    async def delete_user_principal(user_id: str) -> dict[str, bool]:
        async with get_memory_sessionmaker()() as session, session.begin():
            await delete_principal(session, user_id)
        return {"deleted": True}

    @router.put("/policy")
    async def put_policy(body: PolicyBody) -> dict[str, bool]:
        async with get_memory_sessionmaker()() as session, session.begin():
            await upsert_gateway_policy(session, body.to_policy())
        await refresh_gateway_policy()
        return {"ok": True}

    @router.get("/project-sources")
    async def project_sources(user_id: str, kind: str | None = None) -> dict[str, Any]:
        async with get_memory_sessionmaker()() as session:
            grouped = await known_source_keys_by_project(session, user_id, kind=kind)
        return {"sources": {project: sorted(keys) for project, keys in grouped.items()}}

    @router.put("/project-sources")
    async def put_project_source(body: ProjectSourceDeclarationBody) -> dict[str, Any]:
        try:
            async with get_memory_sessionmaker()() as session, session.begin():
                return await upsert_project_source_declaration(
                    session,
                    body.user_id,
                    body.project,
                    body.source_project,
                    submodule_path=body.submodule_path,
                    branch=body.branch,
                )
        except IntegrityError as exc:
            raise HTTPException(
                status_code=409, detail="declaration lost a concurrent insert"
            ) from exc

    @router.get("/events")
    async def events(limit: Annotated[int, Query(ge=1, le=1000)] = 100) -> dict[str, Any]:
        return {"events": [event_to_wire(e) for e in await list_unacked_memory_events(limit)]}

    @router.post("/events/ack")
    async def ack_events(body: AckBody) -> dict[str, int]:
        return {"acked": await ack_memory_events(body.ids)}

    for add_routes in extensions.get_service_routes():
        add_routes(router)
    return router


async def _ingest(request: Request, caller: Caller) -> dict[str, Any]:
    if caller.api_key_id is None:
        req = await _parse_wire(request, IngestServiceRequest.from_wire_dict)
    else:
        payload = await _json_body(request)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="request body must be a JSON object")
        if payload.get("user_id", caller.user_id) != caller.user_id:
            raise HTTPException(
                status_code=403, detail="the service API key belongs to another user"
            )
        req = _decode(
            IngestServiceRequest.from_wire_dict,
            {**payload, "user_id": caller.user_id, "session_content_opt_in": True},
        )
    try:
        return (await execute_service_ingest(req)).to_wire_dict()
    except DirectIngestConsentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DirectIngestValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


def _resolve_request_id(raw: str | None) -> str:
    candidate = raw.strip() if raw else ""
    if 1 <= len(candidate) <= _MAX_REQUEST_ID_LEN and all(" " <= ch <= "~" for ch in candidate):
        return candidate
    return secrets.token_hex(8)


class _RequestTelemetryMiddleware:
    """Pure-ASGI middleware: binds X-Request-ID and records metrics without buffering streams."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _resolve_request_id(Headers(scope=scope).get(REQUEST_ID_HEADER))
        method = str(scope.get("method", ""))
        token = bind_request_id(request_id)
        started = time.perf_counter()
        status_code = 500
        response_started = False
        logged_error = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:  # noqa: BLE001 - surface uniform 500 JSON + correlation id
            logged_error = True
            elapsed = time.perf_counter() - started
            route_label = getattr(scope.get("route"), "path", None) or "unmatched"
            logger.error(
                f"[memory-http] {method} {route_label} -> 500 "
                f"({elapsed * 1000:.1f}ms) rid={request_id}: {safe_exc_text(exc)}",
                exc_info=True,
                meta={
                    "requestId": request_id,
                    "method": method,
                    "route": route_label,
                    "status": 500,
                },
            )
            if response_started:
                raise
            response = JSONResponse(
                {"detail": "internal server error"},
                status_code=500,
                headers={REQUEST_ID_HEADER: request_id},
            )
            await response(scope, receive, send)
        finally:
            elapsed = time.perf_counter() - started
            route_label = getattr(scope.get("route"), "path", None) or "unmatched"
            record_memory_http_request(
                method=method,
                route=route_label,
                status=status_code,
                duration_seconds=elapsed,
            )
            if status_code >= 500 and not logged_error:
                logger.warn(
                    f"[memory-http] {method} {route_label} -> {status_code} "
                    f"({elapsed * 1000:.1f}ms) rid={request_id}",
                    meta={
                        "requestId": request_id,
                        "method": method,
                        "route": route_label,
                        "status": status_code,
                    },
                )
            reset_request_id(token)


def create_app() -> FastAPI:
    app = FastAPI(
        title="MemTrunk Memory Service",
        version=__version__,
        lifespan=_lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    role = memory_env_settings().memory_role
    app.add_middleware(_RequestTelemetryMiddleware)

    @app.exception_handler(RequestValidationError)
    async def refuse_without_echoing_the_body(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """A 422 names the field and the rule, never the value: bodies here carry conversation text
        and endpoint keys, and FastAPI's default answer sends the offending input back."""
        problems = [
            {key: e[key] for key in ("type", "loc", "msg") if key in e} for e in exc.errors()
        ]
        return JSONResponse({"detail": problems}, status_code=422)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        """Liveness plus what an operator must act on. ``status`` is ``degraded`` only when an
        embedder's vector width cannot fit the stored column; a missing LLM endpoint or a plaintext
        endpoint key degrades quality or storage, never availability, and rides in ``warnings``.
        ``selection`` names the provider that holds the selection seat and never affects ``status``."""
        endpoint = await llm_endpoint_status(get_memory_sessionmaker())
        dim = service_workers.current_embedder_dim()
        return {
            "status": "degraded" if dim.ok is False else "ok",
            "role": role,
            "version": __version__,
            "llmEndpointConfigured": endpoint.configured,
            "warnings": list(endpoint.warnings),
            "embedderDim": dim.to_wire(),
            "workers": snapshot_memory_heartbeats(),
            "selection": await selection_block(),
        }

    @app.get("/metrics", dependencies=[Depends(require_service_token)])
    async def metrics() -> Response:
        body, content_type = render_memory_metrics()
        return Response(body, headers={"Content-Type": content_type})

    if serves_api(role):
        app.include_router(_admin_router())
        app.include_router(_v1_router())

        @app.post("/v1/ingest")
        async def ingest(request: Request, caller: Caller = ingest_caller) -> dict[str, Any]:
            return await _ingest(request, caller)

        @app.post("/mcp")
        async def mcp(request: Request, caller: Caller = mcp_caller) -> Response:
            if caller.user_id is None:
                raise HTTPException(
                    status_code=400, detail=f"{USER_HEADER} is required with a service token"
                )
            try:
                payload = await request.json()
            except ValueError:  # JSONDecodeError and UnicodeDecodeError are both ValueErrors
                return JSONResponse(
                    mcp_server.rpc_error(None, mcp_server.PARSE_ERROR, "Parse error")
                )
            key = None if caller.api_key_id is None else f"svc:{caller.api_key_id}"
            status, body = await mcp_server.handle_payload(
                mcp_server.mcp_actor(caller.user_id), key, payload
            )
            return (
                Response(status_code=202)
                if body is None
                else JSONResponse(body, status_code=status)
            )

    return app
