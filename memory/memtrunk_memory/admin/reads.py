"""The console's memory reads: recall debug, browse, entities, graph and the memory half of the overview.

Self-scoped by default: the caller's identity is the only scope. The single gated exception (knob
``memoryAdminAccess``, default ON) lets a master admin or auditor name another user, and only for
these reads; every other operation stays self-scoped whatever the role. Resolving to another user is
the one path that exposes someone else's memory, so the gateway audits it, once, by calling ``subject``
before the read runs.
"""

from __future__ import annotations

import asyncio
import math
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping
from functools import partial
from typing import Any, TypeVar

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.platform.engine import get_memory_sessionmaker
from ..shared.platform.vector_type import VECTOR_DIM
from ..clients.embedder_client import current_embedder_model
from ..ingestion.enrichment import effective_min_content_chars, memory_enrichment_enabled
from ..ingestion.consolidation_memory_gate import DeepScope
from ..ingestion.enrichment_backlog_cache import get_enrichment_backlog
from ..ingestion.llm_endpoint_status import NO_ENDPOINT_WARNING, llm_endpoint_status
from ..ingestion.summarizer import effective_summarizer_provider
from ..ingestion.summarizer_resolution import (
    adjudication_available_for,
    llm_summarizer_available_for,
)
from ..injection.injection import effective_injection_max_chars
from ..observability.recall_metrics import recall_metrics_snapshot
from ..repositories import principals, recall_total
from ..repositories.embed_worker_state import (
    ENRICHMENT_WORKER_NAME,
)
from ..repositories.embed_worker_state import (
    get_state as get_embed_worker_state,
)
from ..repositories.label_stat import label_aggregate, label_aggregate_v2
from ..repositories.memory_project_share import (
    list_shared_projects_for_user as project_share_list_for_user,
)
from ..repositories.memory_project_share import (
    other_members as project_share_other_members,
)
from ..repositories.project_memory_sources import list_for_user as project_sources_list_for_user
from ..repositories.recall_stat import health_aggregate as recall_health_aggregate
from ..repositories.stats import (
    awaiting_consolidation_by_project as stats_awaiting_consolidation_by_project,
)
from ..repositories.stats import (
    awaiting_embedding_by_project as stats_awaiting_embedding_by_project,
)
from ..repositories.stats import (
    browse_entities as stats_browse_entities,
)
from ..repositories.stats import (
    browse_memories as stats_browse_memories,
)
from ..repositories.stats import (
    count_knowledge_docs as stats_count_knowledge_docs,
)
from ..repositories.stats import (
    embed_backlog as stats_embed_backlog,
)
from ..repositories.stats import (
    entity_subgraph as stats_entity_subgraph,
)
from ..repositories.stats import (
    graph_counts as stats_graph_counts,
)
from ..repositories.stats import (
    knowledge_type_counts as stats_knowledge_type_counts,
)
from ..repositories.stats import (
    project_counts as stats_project_counts,
)
from ..repositories.stats import (
    tier_counts as stats_tier_counts,
)
from ..retrieval.recall import (
    effective_max_per_session,
    effective_recall_candidates,
    effective_recall_k,
    effective_recency_weight,
    effective_rerank_top_n,
    recall,
)
from ..retrieval.rerank import effective_rerank_max_chars
from ..shared import recall_limits, recall_places, recall_timing
from ..shared.knob_store import knob_snapshot
from ..shared.models import MemoryRecallTotal
from ..shared.runtime_config import low_confidence_floor_default
from ..shared.platform.logs import logger
from ..shared.memory_state import FeatureState, blocks_consolidation, deep_root_default, deep_state
from ..shared.project_scope import expand_project_scope
from ..shared.runtime_config import get_settings as memory_env_settings
from ..shared.runtime_config import int_setting
from .envelope import AdminCall, AdminResult, AuditEvent, MemoryActor, MemoryAdminError
from .settings_view import embedder_health_view, memory_settings_view

NO_PROJECT = "(none)"

_T = TypeVar("_T")


def resolve_subject(actor: MemoryActor, requested: str | None) -> str:
    """Whose memory a read targets: the caller's own, unless a master admin or auditor names another
    user while ``memoryAdminAccess`` is on. Every other caller and a disabled gate degrade to the
    caller's own id, so no parameter can widen a normal user's view."""
    if (
        requested
        and requested != actor.user_id
        and actor.can_read_all
        and knob_snapshot().get("memoryAdminAccess") is True
    ):
        return requested
    return actor.user_id


def _admin_read(actor: MemoryActor, subject: str) -> tuple[AuditEvent, ...]:
    """The audit row of a cross-user read. The path, never the query string, which carries the
    caller's raw search text, says which read was used."""
    if subject == actor.user_id:
        return ()
    return (AuditEvent("memory.adminRead", "user", subject, after={"path": actor.request_path}),)


async def subject(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Resolve and audit the subject of a read the gateway composes with data of its own."""
    resolved = resolve_subject(actor, call.query["userId"])
    return AdminResult({"userId": resolved}, _admin_read(actor, resolved))


async def _links(session: AsyncSession, user_id: str) -> dict[str, str]:
    principal = await principals.get_principal(session, user_id)
    return dict(principal.links) if principal else {}


async def recall_rows(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """The subject's own top-k recall rows for a query, best-first.

    404 when memory enrichment is disabled. An empty query degrades to an empty result rather than a
    validation error, matching recall's own fail-open contract. A project that takes part in the
    subject's link map widens the scope to every linked key, so a company-shared project recalls
    across every teammate's local checkout path.
    """
    if not memory_enrichment_enabled():
        raise MemoryAdminError(404, "Memory recall not enabled")
    query = call.query
    subject_id = resolve_subject(actor, query["userId"])
    tiers = query["tiers"]
    tier_list = [t.strip() for t in tiers.split(",") if t.strip()] if tiers else None
    # Opened after the gates above, so a refused request writes no line.
    with recall_timing.recall_line("admin"), recall_places.asked_by(actor.user_id):
        work = partial(_subject_recall, subject_id, query, tier_list)
        rows = await recall_limits.within_recall_time(work, list)
    return AdminResult({"rows": rows})


async def _subject_recall(
    subject_id: str, query: Mapping[str, Any], tiers: list[str] | None
) -> list[dict[str, Any]]:
    project = query["project"]
    scoped_project: str | list[str] | None = project
    if project is not None:
        async with get_memory_sessionmaker()() as session:
            links = await _links(session, subject_id)
        scoped_project = expand_project_scope(links, project)
    return await recall(
        get_memory_sessionmaker(),
        user_id=subject_id,
        query=query["query"],
        k=query["k"],
        tiers=tiers,
        project=scoped_project,
        # An explicit project-less query keeps its documented cross-project scope. Narrowing
        # applies only to requests whose project FAILED to resolve. This one asked for no scope.
        cross_project=scoped_project is None,
    )


async def browse_memories(actor: MemoryActor, call: AdminCall) -> AdminResult:
    query = call.query
    subject_id = resolve_subject(actor, query["userId"])
    body = await stats_browse_memories(
        get_memory_sessionmaker(),
        user_id=subject_id,
        tier=query["tier"],
        knowledge_type=query["knowledgeType"],
        project=query["project"],
        q=query["q"],
        limit=query["limit"],
        offset=query["offset"],
    )
    return AdminResult(body)


async def browse_entities(actor: MemoryActor, call: AdminCall) -> AdminResult:
    query = call.query
    subject_id = resolve_subject(actor, query["userId"])
    body = await stats_browse_entities(
        get_memory_sessionmaker(),
        user_id=subject_id,
        entity_type=query["type"],
        q=query["q"],
        limit=query["limit"],
        offset=query["offset"],
    )
    return AdminResult(body)


async def entity_graph(actor: MemoryActor, call: AdminCall) -> AdminResult:
    subject_id = resolve_subject(actor, call.query["userId"])
    body = await stats_entity_subgraph(
        get_memory_sessionmaker(), user_id=subject_id, entity_name=call.query["entity"]
    )
    return AdminResult(body)


async def _embed_metrics_view(sm: async_sessionmaker[AsyncSession]) -> dict[str, Any]:
    """Embed-pipeline snapshot: the global NULL-embedding/quarantine backlog plus the
    enrichment worker's adaptive-batch and throughput state row. State fields are None before the
    worker has ever ticked; only an actual repository error (e.g. the statement timeout) raises, for
    the caller to catch.

    Both reads share ONE checkout: this runs sequentially after the overview's gather, so a second
    checkout would widen that read's concurrent-connection ceiling.

    ``drainEtaMinutes`` is nullEmbedding over the last measured throughput: a straight-line
    projection that ignores newly captured rows, None when throughput is unknown or zero.
    """
    async with sm() as session:
        backlog = await stats_embed_backlog(sm, session=session)
        state = await get_embed_worker_state(sm, ENRICHMENT_WORKER_NAME, session=session)
    rate = state.ratePerMin if state else None
    return {
        "ratePerMin": rate,
        "drainEtaMinutes": math.ceil(backlog["nullEmbedding"] / rate) if rate else None,
        "rowsEmbedded": state.rowsEmbedded if state else None,
        "nullEmbedding": backlog["nullEmbedding"],
        "quarantined": backlog["quarantined"],
        "maxAttempts": backlog["maxAttempts"],
        "batchSize": state.batchSize if state else None,
        "batchCeiling": state.batchCeiling if state else None,
        "lastFailureKind": state.lastFailureKind if state else None,
        "lastFailureType": state.lastFailureType if state else None,
        "lastFailureAt": state.lastFailureAt if state else None,
        "lastOkAt": state.lastOkAt if state else None,
        "consecutiveUnavailable": state.consecutiveUnavailable if state else None,
        "updatedAt": state.updatedAt if state else None,
    }


async def _label_health_view(sm: async_sessionmaker[AsyncSession], user_id: str) -> dict[str, Any]:
    """The subject's own cumulative outcome-label rollup. A ``v2`` key appears
    only once the subject has v2 labels, so the payload is unchanged until the writer gate has been
    used. Own checkout, for the same reason as ``_embed_metrics_view``."""
    async with sm() as session:
        rollup = await label_aggregate(session, user_id)
        if (v2 := await label_aggregate_v2(session, user_id)) is not None:
            rollup["v2"] = v2
        return rollup


async def _recall_totals_view(
    sm: async_sessionmaker[AsyncSession], user_id: str
) -> tuple[MemoryRecallTotal | None]:
    """The subject's stored recall totals, wrapped so a missing row differs from a failed read.
    Own checkout, for the same reason as ``_embed_metrics_view``."""
    async with sm() as session:
        return (await recall_total.get_totals(session, user_id),)


def _linked_memory_sources(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_project: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_project[row["project"]].append(
            {
                "sourceProject": row["sourceProject"],
                "kind": row["kind"],
                "submodulePath": row["submodulePath"],
                "branch": row["branch"],
                "recallEnabled": row["recallEnabled"],
            }
        )
    return dict(by_project)


def _deep_admin_view(state: FeatureState | None) -> dict[str, Any]:
    """The subject's user-level Deep verdict for the overview; ``None`` (local mode, no mirror row)
    is no admin layer."""
    if state is None:
        return {
            "rootDefault": False,
            "blocked": False,
            "source": "built-in",
            "reason": "not_enabled",
            "since": None,
        }
    return {
        "rootDefault": deep_root_default(state),
        "blocked": blocks_consolidation(state),
        "source": state.source,
        "reason": state.reason,
        "since": state.since,
    }


async def _fail_open(
    label: str,
    read: Callable[..., Awaitable[_T]],
    *args: Any,
    nested_in: AsyncSession | None = None,
    **kwargs: Any,
) -> _T | None:
    """Run one overview read and return ``None`` when it raises, so one slow facet never fails the page.

    A read on a shared session runs inside a SAVEPOINT (*nested_in*). PostgreSQL aborts the whole
    transaction on a statement error or a statement timeout, and only a rollback to the savepoint
    lets the next read on that session run. The log line holds the exception type and never the
    message, because a database error message can carry a connection string. A cancellation is
    not an ``Exception``, so it still propagates.
    """
    try:
        if nested_in is None:
            return await read(*args, **kwargs)
        async with nested_in.begin_nested():
            return await read(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[MemoryOverview] {label} failed: {type(exc).__name__}")
        return None


async def overview(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Everything of the Memory page that memory owns: counts, graph size, pipeline state, backlog,
    speed metrics, share pools and linked sources, all for the subject.

    The gateway composes this with the consent and link state it owns. It sends the subject's Deep
    memory project sets, because the eligible/gated split of the consolidation backlog needs them and
    memory must not read two sources for one answer. A subject whose memory is hard OFF has their
    WHOLE backlog reported as gated, so the panel agrees with the worker, which refuses it; an admin
    Deep default ON is the root default a project with no explicit ancestor falls back to.

    Page-load perf: the three cheap same-table session_memory counts and the share and
    source reads share ONE session; the remaining independent reads (graph, both pipeline backlogs,
    the summarizer probes) then run concurrently on their own sessions, never more than 5 memory-pool
    connections at once. ``enrichmentBacklog`` is GLOBAL pipeline state served from a short-TTL cache.

    Every count facet fails open on its own. A facet whose query raises is ``None`` and sets
    ``degraded``, and every other facet is unaffected. The facets are ``memoryHealth``, ``tiers``,
    ``knowledgeTypes``, ``projects``, ``knowledgeDocs``, ``graph``, ``awaitingEmbedding``,
    ``awaitingConsolidation``, ``enrichmentBacklog``, ``embedMetrics`` and ``outcomeLabels``. The
    two maps that derive from ``awaitingConsolidation`` are ``None`` with it.
    """
    subject_id = resolve_subject(actor, call.body["userId"])
    deep_enabled, deep_disabled = (
        set(call.body["deepEnabledProjects"]),
        set(call.body["deepDisabledProjects"]),
    )
    sm = get_memory_sessionmaker()
    server = knob_snapshot()
    memory_env = memory_env_settings()
    async with sm() as session:
        embedder_health = await embedder_health_view(session)
        linked_memory_sources = _linked_memory_sources(
            await project_sources_list_for_user(session, subject_id)
        )
        shared_projects = await project_share_list_for_user(session, subject_id)
        member_ids = await project_share_other_members(
            session, subject_id, shared_projects, same_org_only=not actor.can_read_all
        )
        on_session = partial(_fail_open, nested_in=session)
        memory_health = await on_session(
            "memory health",
            recall_health_aggregate,
            session,
            subject_id,
            low_confidence_floor=server.get(
                "memoryLowConfidenceFloor", low_confidence_floor_default()
            ),
        )
        tiers = await on_session(
            "tier counts", stats_tier_counts, sm, user_id=subject_id, session=session
        )
        knowledge_types = await on_session(
            "knowledge type counts",
            stats_knowledge_type_counts,
            sm,
            user_id=subject_id,
            session=session,
        )
        projects = await on_session(
            "project counts", stats_project_counts, sm, user_id=subject_id, session=session
        )
        knowledge_docs = await on_session(
            "knowledge doc count",
            stats_count_knowledge_docs,
            sm,
            user_id=subject_id,
            session=session,
        )
        deep_gate = (
            (await principals.get_gate_inputs(session, [subject_id])).get(subject_id)
            if actor.auth_enabled
            else None
        )
        links = await principals.get_links(session, subject_id)
    deep = deep_state(deep_gate) if deep_gate is not None else None
    memory_off = deep is not None and blocks_consolidation(deep)
    root_default = deep is not None and deep_root_default(deep)
    # Whether the subject has a resolvable LLM summarizer for the digest stage. Reuses the
    # worker's exact resolution path so it can never disagree with the toggle route's HARD-BLOCK.
    (
        graph,
        awaiting_embedding,
        awaiting_consolidation,
        summarizer_llm_configured,
        adjudicator_summarizer_configured,
    ) = await asyncio.gather(
        _fail_open("graph counts", stats_graph_counts, sm, user_id=subject_id),
        _fail_open(
            "awaiting embedding counts",
            stats_awaiting_embedding_by_project,
            sm,
            user_id=subject_id,
            min_content_chars=effective_min_content_chars(),
        ),
        _fail_open(
            "awaiting consolidation counts",
            stats_awaiting_consolidation_by_project,
            sm,
            user_id=subject_id,
        ),
        llm_summarizer_available_for(sm, subject_id, "digest"),
        adjudication_available_for(sm, subject_id),
    )
    warnings = [] if summarizer_llm_configured else [NO_ENDPOINT_WARNING]
    if not actor.auth_enabled or actor.is_master_admin:
        instance_warnings = (await llm_endpoint_status(sm)).warnings
        warnings.extend(w for w in instance_warnings if w != NO_ENDPOINT_WARNING)
    enrichment_backlog = await _fail_open("enrichment backlog", get_enrichment_backlog, sm)
    embed_metrics = await _fail_open("embed metrics", _embed_metrics_view, sm)
    label_health = await _fail_open("outcome labels", _label_health_view, sm, subject_id)
    recall_totals_read = await _fail_open("recall totals", _recall_totals_view, sm, subject_id)
    degraded = any(
        facet is None
        for facet in (
            memory_health,
            tiers,
            knowledge_types,
            projects,
            knowledge_docs,
            graph,
            awaiting_embedding,
            awaiting_consolidation,
            enrichment_backlog,
            embed_metrics,
            label_health,
            recall_totals_read,
        )
    )
    eligible = gated = None
    if awaiting_consolidation is not None:
        worker = DeepScope(deep_enabled, deep_disabled, root_default, memory_off, links)
        opened = worker.allowed(awaiting_consolidation.keys() - {NO_PROJECT})
        eligible = {k: v for k, v in awaiting_consolidation.items() if k in opened}
        gated = {k: v for k, v in awaiting_consolidation.items() if k not in eligible}
    body = {
        "settingsGates": memory_settings_view(server),
        "knowledgeDocs": knowledge_docs,
        "summarizerLlmConfigured": summarizer_llm_configured,
        "adjudicatorSummarizerConfigured": adjudicator_summarizer_configured,
        # What an operator must act on, in the memory service /healthz wording. The
        # missing-endpoint line is this subject's own; endpoint key storage lines are instance-wide
        # and shown to admins only.
        "warnings": warnings,
        "sharedProjects": sorted(shared_projects),
        "projectShareMemberIds": member_ids,
        "linkedMemorySources": linked_memory_sources,
        "tiers": tiers,
        "knowledgeTypes": knowledge_types,
        "projects": projects,
        "graph": graph,
        "enrichmentBacklog": enrichment_backlog,
        "awaitingEmbedding": awaiting_embedding,
        "awaitingConsolidation": awaiting_consolidation,
        # The backlog split by whether the project is Deep-memory-eligible; "(none)" is
        # always gated. Each project key appears in exactly one map.
        "awaitingConsolidationEligible": eligible,
        # The subject's user-level Deep verdict (rootDefault = an admin default ON that projects
        # without an explicit ancestor inherit; blocked = an admin forbid or a memory hard off),
        # resolved by the same evaluator the worker and the backlog split above use.
        "deepMemoryAdmin": _deep_admin_view(deep),
        "awaitingConsolidationGated": gated,
        "recallMetrics": recall_metrics_snapshot(
            user_id=subject_id, persisted=recall_totals_read[0] if recall_totals_read else None
        ),
        "pipeline": {
            "embeddingModel": current_embedder_model(),
            "embeddingDim": VECTOR_DIM,
            # The reranker model name is the embedder app's config: it is surfaced from
            # the /healthz probe in the embedderHealth block, not from here.
            "rerankTopN": effective_rerank_top_n(),
            "rerankMaxChars": effective_rerank_max_chars(),
            # Resolved, not raw env, so this block and the gates block report the same value.
            "recallCandidates": effective_recall_candidates(),
            "recallK": effective_recall_k(),
            "maxPerSession": effective_max_per_session(),
            "recencyWeight": effective_recency_weight(),
            "injectionMaxChars": effective_injection_max_chars(),
            "summarizerProvider": effective_summarizer_provider(),
            "summarizerModel": memory_env.memory_summarizer_model,
            # Resolved, not raw env: the value the consolidation worker uses once retuned.
            "consolidationIdleSec": int_setting(
                "memoryConsolidationIdleSec",
                env_default=memory_env.memory_consolidation_idle_sec,
                lo=1,
                hi=604_800,
            ),
        },
        "embedderHealth": embedder_health,
        "memoryHealth": memory_health,
        "embedMetrics": embed_metrics,
        "outcomeLabels": label_health,
        "degraded": degraded,
    }
    return AdminResult(body)
