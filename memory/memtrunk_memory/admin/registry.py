"""The admin operation registry and the three dispatchers the gateway calls.

``ADMIN_OPERATIONS`` is the contract: each entry names its wire path, parameters and result kind, and
memory/openapi.json is generated from it. A dispatcher checks the operation's policy, validates the
parameters against its models and runs the handler, so an in-process call and a future HTTP call take
the same road.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, TypeAdapter, ValidationError

from ..shared import extensions
from . import (
    archive_export,
    consolidation,
    dedup,
    embedder,
    export,
    fallback_summarizer,
    ingest,
    mcp,
    owned,
    projects,
    purge,
    reads,
    sessions,
    settings,
    summarizer,
)
from .envelope import (
    AdminBinary,
    AdminCall,
    AdminResult,
    AdminStream,
    Kind,
    MemoryActor,
    MemoryAdminError,
)
from .policy import Policy, enforce
from .wire import (
    ArchiveExportBody,
    BrowseEntitiesQuery,
    BrowseMemoriesQuery,
    DedupSweepBody,
    DigestAvailabilityBody,
    DigestAvailabilityResponse,
    EmbedderConnectionTestBody,
    EntityGraphQuery,
    FallbackSummarizerPutBody,
    FallbackSummarizerResponse,
    IngestBody,
    McpCaptureTurnCall,
    McpConsolidateCall,
    McpEntitiesCall,
    McpGraphCall,
    McpRecallCall,
    McpRememberCall,
    McpStatusCall,
    MemoryOwnerExport,
    OverviewBody,
    ProjectDeleteBody,
    ProjectSessionsDeleteRequest,
    ProjectSessionsQuery,
    ProjectSessionsResponse,
    ProjectShareBody,
    ProjectShareFanOutBody,
    ProjectSourceAddBody,
    ProjectSourceRecallBody,
    PurgeUserBody,
    RecallQuery,
    SettingsPutBody,
    SubjectQuery,
    SummarizerConfigsResponse,
    SummarizerCrosscheckBody,
    SummarizerPutBody,
    SummarizerTestBody,
    SummarizerTestResponse,
)

Handler = Callable[[MemoryActor, AdminCall], Awaitable[AdminResult | AdminBinary | AdminStream]]


@dataclass(frozen=True, slots=True)
class AdminOp:
    """``gateway_route`` is the (method, path) of the gateway route this operation answers one to one,
    or None for a step the gateway composes with work of its own."""

    op_id: str
    method: str
    path: str
    kind: Kind
    policy: Policy
    handler: Handler
    request_model: type[BaseModel] | None = None
    query_model: type[BaseModel] | None = None
    path_params: Mapping[str, type] = field(default_factory=dict)
    response_model: Any = None
    gateway_route: tuple[str, str] | None = None


def _op(
    op_id: str, method: str, path: str, kind: Kind, policy: Policy, handler: Handler, **kw: Any
) -> AdminOp:
    return AdminOp(op_id, method, f"/v1/admin{path}", kind, policy, handler, **kw)


def _gateway(method: str, path: str) -> tuple[str, str]:
    return method, f"/api/memory{path}"


ADMIN_OPERATIONS: dict[str, AdminOp] = {
    op.op_id: op
    for op in (
        _op(
            "consolidation.dead_letter",
            "get",
            "/consolidation/dead-letter",
            "json",
            Policy.READ_ALL,
            consolidation.dead_letter,
            gateway_route=_gateway("get", "/consolidation/dead-letter"),
        ),
        _op(
            "consolidation.requeue",
            "post",
            "/consolidation/{job_id}/requeue",
            "json",
            Policy.MASTER_ADMIN,
            consolidation.requeue_job,
            path_params={"job_id": int},
            gateway_route=_gateway("post", "/consolidation/{job_id}/requeue"),
        ),
        _op(
            "dedup.sweep",
            "post",
            "/dedup-sweep",
            "json",
            Policy.MASTER_ADMIN,
            dedup.sweep,
            request_model=DedupSweepBody,
            gateway_route=_gateway("post", "/dedup-sweep"),
        ),
        _op(
            "settings.get",
            "get",
            "/settings",
            "json",
            Policy.ANY,
            settings.get_settings,
            gateway_route=_gateway("get", "/settings"),
        ),
        _op(
            "settings.put",
            "put",
            "/settings",
            "json",
            Policy.MASTER_ADMIN,
            settings.put_settings,
            request_model=SettingsPutBody,
            gateway_route=_gateway("put", "/settings"),
        ),
        _op(
            "embedder.test",
            "post",
            "/embedder/test",
            "json",
            Policy.MASTER_ADMIN,
            embedder.probe_connection,
            request_model=EmbedderConnectionTestBody,
            gateway_route=_gateway("post", "/embedder/test"),
        ),
        _op(
            "embedder.logs",
            "get",
            "/embedder/logs",
            "json",
            Policy.MASTER_ADMIN,
            embedder.logs,
            gateway_route=_gateway("get", "/embedder/logs"),
        ),
        _op(
            "embedder.logs_stream",
            "get",
            "/embedder/logs/stream",
            "stream",
            Policy.MASTER_ADMIN,
            embedder.logs_stream,
            gateway_route=_gateway("get", "/embedder/logs/stream"),
        ),
        _op(
            "archive.export",
            "post",
            "/archive/export",
            "stream",
            Policy.MASTER_ADMIN,
            archive_export.export_archive,
            request_model=ArchiveExportBody,
            gateway_route=_gateway("post", "/archive/export"),
        ),
        _op(
            "export.owner",
            "get",
            "/export",
            "binary",
            Policy.ANY,
            export.owner_export,
            response_model=MemoryOwnerExport,
            gateway_route=_gateway("get", "/export"),
        ),
        _op(
            "purge.user",
            "post",
            "/users/{user_id}/purge",
            "json",
            Policy.MASTER_ADMIN,
            purge.purge_user,
            request_model=PurgeUserBody,
            path_params={"user_id": str},
        ),
        _op(
            "sessions.inventory",
            "get",
            "/projects/sessions",
            "json",
            Policy.ANY,
            sessions.project_sessions,
            query_model=ProjectSessionsQuery,
            response_model=ProjectSessionsResponse,
            gateway_route=_gateway("get", "/projects/sessions"),
        ),
        _op(
            "sessions.erase",
            "post",
            "/projects/sessions/delete",
            "json",
            Policy.ANY,
            sessions.erase_sessions,
            request_model=ProjectSessionsDeleteRequest,
        ),
        _op(
            "reads.subject",
            "get",
            "/subject",
            "json",
            Policy.ANY,
            reads.subject,
            query_model=SubjectQuery,
        ),
        _op(
            "reads.recall",
            "get",
            "/recall",
            "json",
            Policy.ANY,
            reads.recall_rows,
            query_model=RecallQuery,
            gateway_route=_gateway("get", "/recall"),
        ),
        _op(
            "reads.overview",
            "post",
            "/overview",
            "json",
            Policy.ANY,
            reads.overview,
            request_model=OverviewBody,
        ),
        _op(
            "reads.memories",
            "get",
            "/memories",
            "json",
            Policy.ANY,
            reads.browse_memories,
            query_model=BrowseMemoriesQuery,
            gateway_route=_gateway("get", "/memories"),
        ),
        _op(
            "reads.owned",
            "post",
            "/memories/owned",
            "json",
            Policy.ANY,
            owned.owned_memories,
            request_model=owned.OwnedMemoriesBody,
            response_model=owned.OwnedMemoriesResponse,
        ),
        _op(
            "reads.entities",
            "get",
            "/entities",
            "json",
            Policy.ANY,
            reads.browse_entities,
            query_model=BrowseEntitiesQuery,
            gateway_route=_gateway("get", "/entities"),
        ),
        _op(
            "reads.graph",
            "get",
            "/graph",
            "json",
            Policy.ANY,
            reads.entity_graph,
            query_model=EntityGraphQuery,
            gateway_route=_gateway("get", "/graph"),
        ),
        _op("mcp.tools", "get", "/mcp/tools", "json", Policy.ANY, mcp.tools),
        _op(
            "mcp.recall",
            "post",
            "/mcp/recall",
            "json",
            Policy.ANY,
            mcp.recall_tool,
            request_model=McpRecallCall,
        ),
        _op(
            "mcp.remember",
            "post",
            "/mcp/remember",
            "json",
            Policy.ANY,
            mcp.remember_tool,
            request_model=McpRememberCall,
        ),
        _op(
            "mcp.capture_turn",
            "post",
            "/mcp/capture-turn",
            "json",
            Policy.ANY,
            mcp.capture_turn_tool,
            request_model=McpCaptureTurnCall,
        ),
        _op(
            "mcp.consolidate",
            "post",
            "/mcp/consolidate",
            "json",
            Policy.ANY,
            mcp.consolidate_tool,
            request_model=McpConsolidateCall,
        ),
        _op(
            "mcp.entities",
            "post",
            "/mcp/entities",
            "json",
            Policy.ANY,
            mcp.entities_tool,
            request_model=McpEntitiesCall,
        ),
        _op(
            "mcp.graph",
            "post",
            "/mcp/graph",
            "json",
            Policy.ANY,
            mcp.graph_tool,
            request_model=McpGraphCall,
        ),
        _op(
            "mcp.status",
            "post",
            "/mcp/status",
            "json",
            Policy.ANY,
            mcp.status_tool,
            request_model=McpStatusCall,
        ),
        _op(
            "ingest.write",
            "post",
            "/ingest",
            "json",
            Policy.ANY,
            ingest.ingest,
            request_model=IngestBody,
        ),
        _op(
            "projects.share",
            "post",
            "/projects/share",
            "json",
            Policy.ANY,
            projects.share,
            request_model=ProjectShareBody,
        ),
        _op(
            "projects.share_fan_out",
            "post",
            "/projects/share/fan-out",
            "json",
            Policy.ANY,
            projects.share_fan_out,
            request_model=ProjectShareFanOutBody,
        ),
        _op(
            "projects.known_sources",
            "get",
            "/projects/known-sources",
            "json",
            Policy.ANY,
            projects.known_sources,
        ),
        _op(
            "projects.source_add",
            "post",
            "/projects/source-add",
            "json",
            Policy.ANY,
            projects.add_source,
            request_model=ProjectSourceAddBody,
        ),
        _op(
            "projects.source_recall",
            "post",
            "/projects/source-recall",
            "json",
            Policy.ANY,
            projects.set_source_recall,
            request_model=ProjectSourceRecallBody,
        ),
        _op(
            "projects.delete",
            "post",
            "/projects/delete",
            "json",
            Policy.ANY,
            projects.delete_project,
            request_model=ProjectDeleteBody,
        ),
        _op(
            "summarizer.list",
            "get",
            "/summarizer",
            "json",
            Policy.ANY,
            summarizer.list_chains,
            response_model=SummarizerConfigsResponse,
            gateway_route=_gateway("get", "/summarizer"),
        ),
        _op(
            "summarizer.put",
            "put",
            "/summarizer",
            "json",
            Policy.ANY,
            summarizer.put_chain,
            request_model=SummarizerPutBody,
        ),
        _op(
            "summarizer.test",
            "post",
            "/summarizer/test",
            "json",
            Policy.ANY,
            summarizer.probe_candidate,
            request_model=SummarizerTestBody,
            response_model=SummarizerTestResponse,
        ),
        _op(
            "summarizer.crosscheck_eligible",
            "post",
            "/summarizer/crosscheck-eligible",
            "json",
            Policy.ANY,
            summarizer.crosscheck_eligible,
            request_model=SummarizerCrosscheckBody,
        ),
        _op(
            "summarizer.digest_available",
            "get",
            "/summarizer/digest-available",
            "json",
            Policy.ANY,
            summarizer.digest_available,
        ),
        _op(
            "summarizer.digest_availability",
            "post",
            "/summarizer/digest-availability",
            "json",
            Policy.ADMIN,
            summarizer.digest_availability,
            request_model=DigestAvailabilityBody,
            response_model=DigestAvailabilityResponse,
        ),
        _op(
            "fallback_summarizer.get",
            "get",
            "/fallback-summarizer",
            "json",
            Policy.READ_ALL,
            fallback_summarizer.get_fallback,
            response_model=FallbackSummarizerResponse,
            gateway_route=_gateway("get", "/fallback-summarizer"),
        ),
        _op(
            "fallback_summarizer.put",
            "put",
            "/fallback-summarizer",
            "json",
            Policy.MASTER_ADMIN,
            fallback_summarizer.put_fallback,
            request_model=FallbackSummarizerPutBody,
            response_model=FallbackSummarizerResponse,
        ),
        *extensions.get_admin_operations(_op),
    )
}


def _parse(
    op: AdminOp,
    path: Mapping[str, Any] | None,
    query: Mapping[str, Any] | None,
    body: Mapping[str, Any] | None,
) -> AdminCall:
    try:
        return AdminCall(
            {
                name: TypeAdapter(kind).validate_python((path or {})[name])
                for name, kind in op.path_params.items()
            },
            op.query_model.model_validate(query or {}).model_dump()
            if op.query_model
            else dict(query or {}),
            op.request_model.model_validate(body).model_dump() if op.request_model else {},
        )
    except ValidationError as exc:
        detail = exc.errors(include_url=False, include_context=False, include_input=False)
        raise MemoryAdminError(422, detail) from exc


async def _run(
    op_id: str,
    kind: Kind,
    actor: MemoryActor,
    path: Mapping[str, Any] | None,
    query: Mapping[str, Any] | None,
    body: Mapping[str, Any] | None,
) -> AdminResult | AdminBinary | AdminStream:
    op = ADMIN_OPERATIONS[op_id]
    if op.kind != kind:
        raise ValueError(f"{op_id} is a {op.kind} operation, not {kind}")
    enforce(op.policy, actor)
    return await op.handler(actor, _parse(op, path, query, body))


async def admin_call(
    op_id: str,
    actor: MemoryActor,
    *,
    path: Mapping[str, Any] | None = None,
    query: Mapping[str, Any] | None = None,
    body: Mapping[str, Any] | None = None,
) -> AdminResult:
    result = await _run(op_id, "json", actor, path, query, body)
    assert isinstance(result, AdminResult)
    return result


async def admin_binary(
    op_id: str,
    actor: MemoryActor,
    *,
    path: Mapping[str, Any] | None = None,
    query: Mapping[str, Any] | None = None,
    body: Mapping[str, Any] | None = None,
) -> AdminBinary:
    result = await _run(op_id, "binary", actor, path, query, body)
    assert isinstance(result, AdminBinary)
    return result


async def admin_stream(
    op_id: str,
    actor: MemoryActor,
    *,
    path: Mapping[str, Any] | None = None,
    query: Mapping[str, Any] | None = None,
    body: Mapping[str, Any] | None = None,
) -> AdminStream:
    result = await _run(op_id, "stream", actor, path, query, body)
    assert isinstance(result, AdminStream)
    return result
