"""The seven MCP memory tools: recall, remember, capture_turn, consolidate, entities, graph, status.

Every tool runs as the caller and nothing in the arguments can name another user. Six tools use only
the caller's memory. ``recall`` can also return rows of other users when project sharing is on
(``_expand_share_scope`` in ``injection/share_scope.py``).
A tool that ran but was refused for a domain reason (a consent opt-out, an oversize payload) is a
normal result with ``isError: true`` so the model can read why. The gateway owns the JSON-RPC
protocol, the caller's authentication and the folding of ``project`` to its canonical form.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit
from typing import Any

from ..ingestion.consolidation import (
    fallback_cap_reached,
    memory_consolidation_enabled,
    run_memory_consolidation_tick,
)
from ..ingestion.direct_ingest import (
    DirectIngestConsentError,
    DirectIngestValidationError,
    execute_service_ingest,
)
from ..ingestion.enrichment import (
    enrich_until_idle,
    memory_enrichment_enabled,
    run_memory_enrichment_tick,
)
from ..clients.embedder_client import dense_state, effective_reranker_provider
from ..clients.local_embedder import configured_model_cached
from ..ingestion.llm_endpoint_status import LOCAL_NO_SUMMARIZER_WARNING, NO_ENDPOINT_WARNING
from ..ingestion.summarizer_resolution import llm_summarizer_available_for
from ..injection.recall_injection import execute_mcp_recall
from ..repositories import consolidation_jobs, principals
from ..repositories.recall_entities import recall_entities, recall_subgraph
from ..repositories.stats import (
    embed_backlog as stats_embed_backlog,
)
from ..repositories.stats import (
    embedding_counts as stats_embedding_counts,
)
from ..repositories.stats import (
    graph_counts as stats_graph_counts,
)
from ..repositories.stats import (
    knowledge_type_counts as stats_knowledge_type_counts,
)
from ..repositories.stats import (
    tier_counts as stats_tier_counts,
)
from ..shared.memory_service_wire import IngestServiceRequest
from ..shared.linked_sets import resolve_linked_sets
from ..shared.platform.clock import now_iso
from ..shared.project_scope import ProjectInjectScope
from ..shared.runtime_config import get_settings
from ..shared.gate_scope import gate_refusal
from ..shared.platform.engine import (
    _sqlite_file_parent,
    get_memory_sessionmaker,
    memory_database_url,
)
from .envelope import AdminCall, AdminResult, AuditEvent, MemoryActor, MemoryAdminError

LOCAL_REQUEST_PATH = "stdio"
_LOCAL_WAIT_ENRICH_MAX_BATCHES = 50
_LOCAL_WAIT_ENRICH_MAX_SECONDS = 60.0

MCP_INSTRUCTIONS = (
    "MemTrunk memory holds the user's durable facts, preferences and project history. "
    "Call memory_recall at the start of a conversation. "
    "Call it also before you answer anything that may depend on earlier work or preferences. "
    "Call memory_remember when the user states a durable preference, decision, fact or "
    "procedure. This server saves and recalls memory only when you call a tool."
)

_PROJECT_PROP = {
    "type": "string",
    "description": "Absolute project path (the repo root). Omit for memory not tied to a project.",
}
_TIER_ENUM = ["semantic", "procedural", "episodic", "working", "knowledge"]

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "memory_recall",
        "description": (
            "Query hybrid memory for relevant facts, procedures and episodic context. Call this "
            "at the start of a conversation, and before answering anything that may depend on "
            "the user's earlier work or preferences."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look up, in natural language."},
                "project": _PROJECT_PROP,
                "tiers": {
                    "type": "array",
                    "items": {"type": "string", "enum": _TIER_ENUM},
                    "description": "Restrict the search to these memory tiers.",
                },
                "k": {},
                "own_rows_only": {"type": "boolean", "description": "Your own memories only."},
                "max_chars": {
                    "type": "integer",
                    "minimum": 200,
                    "maximum": 8000,
                    "description": "Lower the character budget of the returned block.",
                },
                "session_id": {
                    "type": "string",
                    "description": "Current session id; excludes this session's own captures.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_remember",
        "description": (
            "Store a durable memory, observation, fact or procedure so it is immediately "
            "recallable. Call this when the user states a durable preference, decision, fact or "
            "procedure."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "The memory to store."},
                "project": _PROJECT_PROP,
                "kind": {
                    "type": "string",
                    "enum": _TIER_ENUM,
                    "default": "semantic",
                    "description": "Memory tier: facts are semantic, how-tos are procedural.",
                },
                "summary": {"type": "string", "description": "Optional knowledge-type label."},
                "concepts": {"type": "array", "items": {"type": "string"}},
                "entities": {
                    "type": "array",
                    "description": "Named things this memory is about, as strings or objects.",
                    "items": {
                        "oneOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "entity_type": {"type": "string"},
                                },
                                "required": ["name"],
                            },
                        ]
                    },
                },
                "session_id": {"type": "string"},
            },
            "required": ["content"],
        },
    },
    {
        "name": "memory_capture_turn",
        "description": (
            "Capture user and assistant conversation turns from a coding session into the "
            "session memory inbox so they can be consolidated into durable episodic and semantic "
            "memories and the entity graph."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "Stable id of the coding session."},
                "project": _PROJECT_PROP,
                "turns": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 50,
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string", "enum": ["user", "assistant"]},
                            "content": {"type": "string", "description": "The turn's text."},
                            "ts": {"type": "string", "description": "ISO 8601 timestamp."},
                            "turn_id": {
                                "type": "string",
                                "description": "Stable id so a retried capture is stored once.",
                            },
                        },
                        "required": ["role", "content"],
                    },
                },
            },
            "required": ["session_id", "turns"],
        },
    },
    {
        "name": "memory_consolidate",
        "description": (
            "Schedule a session for consolidation, and with wait=true run the enrichment step "
            "and one consolidation tick now, so its captured turns are synthesized into durable "
            "memories, procedures and entity-graph relations."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "The session to consolidate."},
                "project": _PROJECT_PROP,
                "wait": {
                    "type": "boolean",
                    "default": False,
                    "description": "Run the enrichment step and one consolidation tick first.",
                },
            },
            "required": ["session_id"],
        },
    },
    {
        "name": "memory_entities",
        "description": "Browse extracted entities in the user's memory graph.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": _PROJECT_PROP,
                "query": {"type": "string", "description": "Substring of the entity name."},
                "entity_type": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50},
            },
        },
    },
    {
        "name": "memory_graph",
        "description": "Query the 1-hop entity and relation subgraph around a named entity.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity": {"type": "string", "description": "Name of the center entity."},
                "project": _PROJECT_PROP,
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 60},
            },
            "required": ["entity"],
        },
    },
    {
        "name": "memory_status",
        "description": (
            "Check memory health, project consent/scope state and item counts for the "
            "authenticated user."
        ),
        "inputSchema": {"type": "object", "properties": {"project": _PROJECT_PROP}},
    },
]


def _tool_result(
    text: str, structured: dict[str, Any] | None = None, *, is_error: bool = False
) -> dict[str, Any]:
    result: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if structured is not None:
        result["structuredContent"] = structured
    return result


def _recall_k_property() -> dict[str, Any]:
    settings = get_settings()
    maximum = settings.memory_mcp_max_k
    return {
        "type": "integer",
        "minimum": 1,
        "maximum": maximum,
        "description": (
            f"Rows to return, 1 to {maximum}. With no value the recall returns "
            f"{min(settings.memory_mcp_default_k, maximum)} rows. MEMORY_MCP_DEFAULT_K sets this "
            "default and MEMORY_MCP_MAX_K sets the maximum."
        ),
    }


def tool_definitions() -> list[dict[str, Any]]:
    """The tool list. The recall tool advertises the maximum ``k`` that this host accepts."""
    recall_schema = next(tool for tool in _TOOLS if tool["name"] == "memory_recall")["inputSchema"]
    properties = recall_schema["properties"] | {"k": _recall_k_property()}
    return [
        tool | {"inputSchema": recall_schema | {"properties": properties}}
        if tool["name"] == "memory_recall"
        else tool
        for tool in _TOOLS
    ]


async def tools(actor: MemoryActor, call: AdminCall) -> AdminResult:
    return AdminResult({"tools": tool_definitions()})


async def recall_tool(actor: MemoryActor, call: AdminCall) -> AdminResult:
    args = call.body["arguments"]
    result = await execute_mcp_recall(
        user_id=actor.user_id,
        query=args["query"],
        project=args["project"],
        tiers=args["tiers"],
        k=args["k"],
        max_chars=args["max_chars"],
        session_id=args["session_id"],
        own_rows_only=args["own_rows_only"],
    )
    if result["scopeBlocked"]:
        text = "Memory is disabled for this project, so nothing was recalled."
        return AdminResult(_tool_result(text, result))
    return AdminResult(_tool_result(result["formatted"] or "No relevant memories found.", result))


async def remember_tool(actor: MemoryActor, call: AdminCall) -> AdminResult:
    args = call.body["arguments"]
    req = IngestServiceRequest(
        user_id=actor.user_id,
        project=args["project"],
        session_id=args["session_id"],
        turns=[{"role": "user", "content": args["content"]}],
        remember=True,
        tier=args["kind"] or args["tier"] or "semantic",
        knowledge_type=args["summary"] or args["knowledge_type"],
        concepts=args["concepts"],
        entities=[
            {"name": entity}
            if isinstance(entity, str)
            else {key: value for key, value in entity.items() if value is not None}
            for entity in args["entities"]
        ],
        check_capture_consent=False,
        session_content_opt_in=False,
    )
    try:
        resp = await execute_service_ingest(req)
    except (DirectIngestConsentError, DirectIngestValidationError) as exc:
        return AdminResult(_tool_result(str(exc), is_error=True))
    audit = AuditEvent(
        "memory.mcp_remember",
        "user",
        actor.user_id,
        after={
            "project": resp.project,
            "sessionId": resp.session_id,
            "rememberedIds": resp.remembered_ids,
            "apiKeyId": call.body["apiKeyId"],
        },
    )
    text = f"Stored {len(resp.remembered_ids)} memory item(s): {resp.remembered_ids}"
    return AdminResult(_tool_result(text, resp.to_wire_dict()), (audit,))


async def capture_turn_tool(actor: MemoryActor, call: AdminCall) -> AdminResult:
    args = call.body["arguments"]
    req = IngestServiceRequest(
        user_id=actor.user_id,
        project=args["project"],
        session_id=args["session_id"],
        turns=[{k: v for k, v in turn.items() if v is not None} for turn in args["turns"]],
        remember=False,
        check_capture_consent=True,
        session_content_opt_in=True,
    )
    try:
        resp = await execute_service_ingest(req)
    except (DirectIngestConsentError, DirectIngestValidationError) as exc:
        return AdminResult(_tool_result(str(exc), is_error=True))
    summary = {
        "captured": resp.ingested_turns,
        "duplicates": resp.skipped_duplicates,
        "sessionId": resp.session_id,
        "project": resp.project,
    }
    audit = AuditEvent(
        "memory.mcp_capture_turn",
        "user",
        actor.user_id,
        after=summary | {"apiKeyId": call.body["apiKeyId"]},
    )
    text = (
        f"Captured {resp.ingested_turns} turn(s), {resp.skipped_duplicates} duplicate(s) skipped."
    )
    return AdminResult(_tool_result(text, summary), (audit,))


async def consolidate_tool(actor: MemoryActor, call: AdminCall) -> AdminResult:
    args = call.body["arguments"]
    sm = get_memory_sessionmaker()
    await consolidation_jobs.enqueue_idle_sessions(
        sm, sessions=[(actor.user_id, args["session_id"])], now=now_iso()
    )
    enabled = memory_consolidation_enabled()
    reported = enabled
    if enabled and actor.request_path == LOCAL_REQUEST_PATH:
        reported = await _cap_pause(sm, actor.user_id) is None
    consolidated = 0
    if args["wait"] and enabled:
        if actor.request_path != LOCAL_REQUEST_PATH:
            await run_memory_enrichment_tick(sm)
        elif memory_enrichment_enabled():
            await enrich_until_idle(
                sm,
                max_batches=_LOCAL_WAIT_ENRICH_MAX_BATCHES,
                max_seconds=_LOCAL_WAIT_ENRICH_MAX_SECONDS,
            )
        consolidated = await run_memory_consolidation_tick(sm)
    summary = {
        "sessionId": args["session_id"],
        "project": args["project"],
        "queued": True,
        "waited": args["wait"] and enabled,
        "consolidationEnabled": reported,
        "consolidatedSessions": consolidated,
    }
    audit = AuditEvent(
        "memory.mcp_consolidate",
        "user",
        actor.user_id,
        after=summary | {"apiKeyId": call.body["apiKeyId"]},
    )
    if not enabled:
        text = "Session queued; consolidation is disabled, so it runs once an admin enables it."
    elif args["wait"]:
        text = (
            "Session queued; the enrichment step and one consolidation tick ran "
            f"({consolidated} session(s))."
        )
    else:
        text = "Session queued for consolidation."
    return AdminResult(_tool_result(text, summary), (audit,))


async def _inject_scope(user_id: str) -> ProjectInjectScope:
    """The recall switches of *user_id*. With no setting off, the links change no answer."""
    async with get_memory_sessionmaker()() as session:
        scope = (await principals.load_inject_scopes(session, {user_id: {}}))[user_id]
        if not scope.explicit_off:
            return scope
        links = await principals.get_links(session, user_id)
    on, off = resolve_linked_sets(links, scope.explicit_on, scope.explicit_off, root_default=True)
    return ProjectInjectScope(frozenset(on), frozenset(off))


async def entities_tool(actor: MemoryActor, call: AdminCall) -> AdminResult:
    args = call.body["arguments"]
    project = args["project"]
    if (scope := await _inject_scope(actor.user_id)).is_excluded(project):
        return AdminResult(
            _tool_result(
                "Memory is disabled for this project.",
                {"entities": [], "project": project, "scopeBlocked": True},
            )
        )
    rows = await recall_entities(
        get_memory_sessionmaker(),
        scope=scope,
        user_id=actor.user_id,
        entity_type=args["entity_type"],
        q=args["query"],
        limit=args["limit"],
        project=project,
    )
    text = "\n".join(
        f"- {row['name']} ({row['entityType']}, {row['mentionCount']} mentions)" for row in rows
    )
    return AdminResult(
        _tool_result(text or "No entities found.", {"entities": rows, "project": project})
    )


async def graph_tool(actor: MemoryActor, call: AdminCall) -> AdminResult:
    args = call.body["arguments"]
    if not (entity := args["entity"] or args["center"]):
        raise MemoryAdminError(422, "entity is required")
    project = args["project"]
    if (scope := await _inject_scope(actor.user_id)).is_excluded(project):
        return AdminResult(
            _tool_result(
                "Memory is disabled for this project.",
                {"nodes": [], "edges": [], "project": project, "scopeBlocked": True},
            )
        )
    subgraph = await recall_subgraph(
        get_memory_sessionmaker(),
        scope=scope,
        user_id=actor.user_id,
        entity_name=entity,
        limit=args["limit"],
        project=project,
    )
    nodes, edges = subgraph["nodes"], subgraph["edges"]
    if not nodes:
        return AdminResult(_tool_result("No such entity in memory.", subgraph))
    names = {node["id"]: node["name"] for node in nodes}
    lines = [f"{len(nodes)} entities, {len(edges)} relations"] + [
        f"- {names[edge['source']]} -[{edge['relationType']}]-> {names[edge['target']]}"
        for edge in edges
        if edge["source"] in names and edge["target"] in names
    ]
    return AdminResult(_tool_result("\n".join(lines), subgraph))


async def _cap_pause(sm: Any, user_id: str) -> tuple[float, float] | None:
    """``(spent, cap)`` when the daily cap of the fallback summarizer pauses consolidation."""
    try:
        return await fallback_cap_reached(sm, user_id)
    except Exception:  # noqa: BLE001 - a status call never fails for a failed spend read
        return None


async def _local_consolidation_status(
    sm: Any, user_id: str, llm_configured: bool
) -> dict[str, Any]:
    """What the local engine says about its digests: on or off, the wire protocol, the host that
    gets the turns (never a key, a path or a query), a pause at the daily cap, and a refusal of
    the working directory. Each of the last two adds one line to ``warnings``."""
    settings = get_settings()
    paused = await _cap_pause(sm, user_id) if llm_configured else None
    refusal = gate_refusal(str(Path.cwd())) if llm_configured else None
    resumes = (datetime.now(UTC) + timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
    warnings = []
    if paused:
        warnings.append(
            f"Consolidation is paused: the summarizer spent {paused[0]:.2f} USD of its daily cap "
            f"of {paused[1]:.2f} USD. It resumes at {resumes}."
        )
    if refusal:
        warnings.append(f"Consolidation is off in this directory: {refusal}.")
    return {
        "consolidationEnabled": llm_configured
        and memory_consolidation_enabled()
        and paused is None
        and refusal is None,
        "summarizerProtocol": settings.memory_summarizer_protocol if llm_configured else None,
        "summarizerHost": (
            urlsplit(settings.memory_summarizer_base_url).hostname if llm_configured else None
        ),
        "consolidationResumesAt": resumes if paused else None,
        "pausedWarnings": warnings,
    }


async def status_tool(actor: MemoryActor, call: AdminCall) -> AdminResult:
    project = call.body["arguments"]["project"]
    sm = get_memory_sessionmaker()
    async with sm() as session:
        links = {actor.user_id: await principals.get_links(session, actor.user_id)}
        scope = (await principals.load_inject_scopes(session, links))[actor.user_id]
        capture_disabled = await principals.get_capture_disabled_projects(session, actor.user_id)
    (
        tier_counts,
        knowledge_type_counts,
        graph_counts,
        embed_backlog,
        embedding_counts,
        llm_configured,
    ) = await asyncio.gather(
        stats_tier_counts(sm, user_id=actor.user_id),
        stats_knowledge_type_counts(sm, user_id=actor.user_id),
        stats_graph_counts(sm, user_id=actor.user_id),
        stats_embed_backlog(sm),
        stats_embedding_counts(sm, user_id=actor.user_id),
        llm_summarizer_available_for(sm, actor.user_id, "digest"),
    )
    dense = await asyncio.to_thread(dense_state)
    local = actor.request_path == LOCAL_REQUEST_PATH
    warnings = (
        [] if llm_configured else [LOCAL_NO_SUMMARIZER_WARNING if local else NO_ENDPOINT_WARNING]
    )
    local_status: dict[str, Any] = {}
    if local:
        if not dense.live:
            warnings.append(f"Recall is lexical only: {dense.reason}. {dense.fix}")
        local_status = await _local_consolidation_status(sm, actor.user_id, llm_configured)
        warnings += local_status.pop("pausedWarnings")
    status = {
        "userId": actor.user_id,
        "memoryEffectivelyActive": True,
        "memoryEnrichmentEnabled": memory_enrichment_enabled(),
        "project": project,
        "projectInjectEnabled": None if project is None else not scope.is_excluded(project),
        "projectCaptureEnabled": None if project is None else project not in capture_disabled,
        "tierCounts": tier_counts,
        "knowledgeTypeCounts": knowledge_type_counts,
        "graphCounts": graph_counts,
        "embedBacklog": embed_backlog,
        "llmEndpointConfigured": llm_configured,
        "embeddingProvider": dense.provider,
        "embeddingModel": dense.model,
        "embeddedCount": embedding_counts["embedded"],
        "unembeddedCount": embedding_counts["unembedded"],
        "denseLive": dense.live,
        "rerankerProvider": effective_reranker_provider(),
        "warnings": warnings,
    }
    if local:
        data_dir = _sqlite_file_parent(memory_database_url())
        status |= local_status | {
            "modelCached": configured_model_cached(),
            "dataDir": None if data_dir is None else str(data_dir),
        }
    where = f" for {project}" if project else ""
    text = (
        f"Memory is active{where}: {sum(tier_counts.values())} items "
        f"({', '.join(f'{tier} {n}' for tier, n in sorted(tier_counts.items())) or 'none'}), "
        f"{graph_counts['entities']} entities, {graph_counts['relations']} relations."
    )
    if project:
        text += (
            f" Recall is {'on' if status['projectInjectEnabled'] else 'off'} and capture is "
            f"{'on' if status['projectCaptureEnabled'] else 'off'} for this project."
        )
    text += "".join(f" Warning: {warning}" for warning in warnings)
    return AdminResult(_tool_result(text, status))
