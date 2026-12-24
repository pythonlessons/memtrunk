"""Bounded owner/project erasure; the caller owns the single transaction."""

from collections import deque
from itertools import batched, islice
from typing import Any, cast

from sqlalchemy import JSON, CursorResult, Select, String, case, delete, false, func, or_, select
from sqlalchemy import cast as sql_cast
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared import extensions
from ..shared.models import (
    MEMORY_RESTATED_TIER,
    ConsolidationJob,
    ConsolidationJobProgress,
    MemoryCaptureTurn,
    MemoryConcept,
    MemoryEntityMention,
    MemoryInjectionEvent,
    MemoryInjectionSignal,
    MemoryLabelStat,
    MemoryRelation,
    SessionMemory,
    SessionMemoryArchive,
    SessionMemoryChunk,
    UsefulnessToolExcerpt,
)
from . import agent_report, memory_injection_query, restatement, subagent_turn_fact_run
from .erase_guard import lock_for_erase
from .graph import delete_mentions, delete_relations, reconcile_entities
from .label_stat import MEMORY_SCOPE_KINDS

MAX_LINEAGE_ROWS = 5000
MAX_LINEAGE_EDGES = 20000
# The text budget of one lineage query. It cannot refuse a closure that MAX_LINEAGE_EDGES accepts: the
# service writes each id once in a list, so an edge takes 12 characters at most. The spare 4 for each
# edge cover the NULL values of MAX_LINEAGE_ROWS rows.
MAX_LINEAGE_BYTES = 16 * MAX_LINEAGE_EDGES
BATCH = 200


class SessionErasureConflict(Exception):
    def __init__(self, *, count: int = 1) -> None:
        self.count = count
        super().__init__(
            "Session lineage is mixed, outside this project, or exceeds the safety bound"
        )


async def inventory(session: AsyncSession, *, user_id: str, project: str | None) -> dict[str, Any]:
    scope = (SessionMemory.userId == user_id, SessionMemory.project == project)
    # No count includes a restatement. A session with only restatements stays in the list, so the
    # owner can erase it.
    original = SessionMemory.tier != MEMORY_RESTATED_TIER
    totals = (
        await session.execute(
            select(
                SessionMemory.sessionId,
                func.count().filter(original),
                func.min(SessionMemory.ts),
                func.max(SessionMemory.ts),
            )
            .where(*scope, SessionMemory.sessionId.is_not(None))
            .group_by(SessionMemory.sessionId)
            .order_by(func.max(SessionMemory.ts).desc(), SessionMemory.sessionId)
            .limit(201)
        )
    ).all()
    sessions: list[dict[str, Any]] = [
        {
            "sessionId": sid,
            "rowCount": count,
            "firstTs": first,
            "lastTs": last,
            "tierCounts": {},
            "originClassCounts": {"unknown": 0},
            "sessionKindCounts": {"unknown": 0},
        }
        for sid, count, first, last in totals[:200]
    ]
    by_id = {row["sessionId"]: row for row in sessions}
    for column, key in (
        (SessionMemory.tier, "tierCounts"),
        (SessionMemory.originClass, "originClassCounts"),
        (SessionMemory.sessionKind, "sessionKindCounts"),
    ):
        rows = (
            await session.execute(
                select(SessionMemory.sessionId, column, func.count())
                .where(*scope, SessionMemory.sessionId.in_(by_id), original)
                .group_by(SessionMemory.sessionId, column)
            )
        ).all()
        for sid, value, count in rows:
            label = value or "unknown"
            by_id[sid][key][label] = by_id[sid][key].get(label, 0) + count
    null_rows = (
        await session.scalar(
            select(func.count())
            .select_from(SessionMemory)
            .where(*scope, SessionMemory.sessionId.is_(None), original)
        )
        or 0
    )
    return {"sessions": sessions, "nullSessionRows": null_rows, "truncated": len(totals) > 200}


def _bounded_sources(row_id: Any, column: Any) -> tuple[Any, Any]:
    """Each row's lineage and the query's running text size. Past the budget the lineage is NULL."""
    size = func.sum(func.length(sql_cast(column, String))).over(order_by=row_id)
    return case((size <= MAX_LINEAGE_BYTES, column), else_=None), size


def _sources(value: Any) -> set[int]:
    if value is None:
        return set()
    if not isinstance(value, list) or any(type(i) is not int or not 0 < i < 2**31 for i in value):
        raise SessionErasureConflict()
    return set(value)


def _intersects(session: AsyncSession, column: Any, frontier: list[int]) -> Any:
    if session.get_bind().dialect.name == "postgresql":
        array = case((func.json_typeof(column) == "array", column), else_=sql_cast([], JSON))
        elements = func.json_array_elements(array).table_valued("value")
    else:
        elements = func.json_each(column).table_valued("value")
    return (
        select(1)
        .select_from(elements)
        .where(sql_cast(elements.c.value, String).in_([str(id) for id in frontier]))
        .exists()
    )


async def _closure(
    session: AsyncSession, *, user_id: str, project: str | None, session_ids: list[str]
) -> tuple[set[int], set[int]]:
    metadata = select(
        SessionMemory.id, *_bounded_sources(SessionMemory.id, SessionMemory.sourceIds)
    )
    roots = (
        await session.execute(
            metadata.where(
                SessionMemory.userId == user_id,
                SessionMemory.project == project,
                or_(
                    SessionMemory.sessionId.in_(session_ids),
                    SessionMemory.sourceSession.in_(session_ids),
                ),
            ).limit(MAX_LINEAGE_ROWS + 1)
        )
    ).all()
    sources: dict[int, set[int]] = {}
    relation_sources: dict[int, set[int]] = {}
    edge_count = 0

    def remember(rows: Any, destination: dict[int, set[int]]) -> list[int]:
        nonlocal edge_count
        added = []
        for id, value, size in rows:
            if id in destination:
                continue
            if (size or 0) > MAX_LINEAGE_BYTES or len(destination) >= MAX_LINEAGE_ROWS:
                raise SessionErasureConflict()
            destination[id] = parents = _sources(value)
            edge_count += len(parents)
            if edge_count > MAX_LINEAGE_EDGES:
                raise SessionErasureConflict()
            added.append(id)
        return added

    own = remember(roots, sources)
    pending = deque(own)
    while pending:
        frontier = list(islice(pending, 0, BATCH))
        for _ in frontier:
            pending.popleft()
        intersects = _intersects(session, SessionMemory.sourceIds, frontier)
        # A descendant outside the exact project cannot be erased by this operation.
        if (
            await session.scalar(
                select(SessionMemory.id)
                .where(
                    SessionMemory.userId == user_id,
                    SessionMemory.project.is_distinct_from(project),
                    intersects,
                )
                .limit(1)
            )
            is not None
        ):
            raise SessionErasureConflict()
        rows = (
            await session.execute(
                metadata.where(
                    SessionMemory.userId == user_id,
                    SessionMemory.project == project,
                    intersects,
                ).limit(MAX_LINEAGE_ROWS + 1)
            )
        ).all()
        pending.extend(remember(rows, sources))
        relations = (
            await session.execute(
                select(
                    MemoryRelation.id,
                    *_bounded_sources(MemoryRelation.id, MemoryRelation.sourceMemoryIds),
                )
                .where(
                    MemoryRelation.userId == user_id,
                    _intersects(session, MemoryRelation.sourceMemoryIds, frontier),
                )
                .limit(MAX_LINEAGE_ROWS + 1)
            )
        ).all()
        remember(relations, relation_sources)
    doomed = set(sources)
    # Retention deletes old turns, so a row of these sessions can name a parent that is gone. A row
    # that only the lineage reaches, and each relation, must keep all parents in the delete set.
    # SQLite reuses a deleted id, so a missing parent can show that another id there is stale too.
    own_lineages = [sources[id] for id in own]
    existing: set[int] = set()
    for batch in batched(set().union(*own_lineages) - doomed, BATCH):
        query = select(SessionMemory.id).where(SessionMemory.id.in_(batch))
        existing.update(await session.scalars(query))
    strict = (*(sources[id] for id in doomed.difference(own)), *relation_sources.values())
    conflicts = sum(bool(parents & existing) for parents in own_lineages)
    conflicts += sum(bool(parents - doomed) for parents in strict)
    if conflicts:
        raise SessionErasureConflict(count=conflicts)
    return doomed, set(relation_sources)


async def _delete(session: AsyncSession, model: Any, *predicates: Any) -> int:
    result = await session.execute(delete(model).where(*predicates))
    return cast(CursorResult[Any], result).rowcount or 0


def _other_project_sessions(
    user_id: str, project: str | None, session_ids: list[str] | Select[Any]
) -> Any:
    """The *session_ids* this user also has memory or captured turns for in ANOTHER project."""
    return (
        select(SessionMemory.sessionId)
        .where(
            SessionMemory.userId == user_id,
            SessionMemory.sessionId.in_(session_ids),
            SessionMemory.project.is_distinct_from(project),
        )
        .union(
            select(MemoryCaptureTurn.sessionId).where(
                MemoryCaptureTurn.userId == user_id,
                MemoryCaptureTurn.sessionId.in_(session_ids),
                MemoryCaptureTurn.project.is_distinct_from(project),
            )
        )
    )


async def delete_project_rows(session: AsyncSession, *, user_id: str, project: str | None) -> None:
    """Delete this user's injection events, signals and consolidation jobs of one project (None =
    the null bucket).

    Call it after the rows that an extension keeps against those events are gone. A job names a
    session across projects, so a job whose session also has rows in another project stays. Never
    touches another user's rows or another project's."""
    events = select(MemoryInjectionEvent.id).where(
        MemoryInjectionEvent.userId == user_id, MemoryInjectionEvent.project == project
    )
    await _delete(session, MemoryInjectionSignal, MemoryInjectionSignal.eventId.in_(events))
    await _delete(
        session,
        MemoryInjectionEvent,
        MemoryInjectionEvent.userId == user_id,
        MemoryInjectionEvent.project == project,
        MemoryInjectionEvent.id.in_(events),
    )
    scoped_jobs = select(ConsolidationJob.sessionId).where(
        ConsolidationJob.userId == user_id, ConsolidationJob.project == project
    )
    jobs = select(ConsolidationJob.id).where(
        ConsolidationJob.userId == user_id,
        ConsolidationJob.project == project,
        ConsolidationJob.sessionId.not_in(_other_project_sessions(user_id, project, scoped_jobs)),
    )
    await _delete(session, ConsolidationJobProgress, ConsolidationJobProgress.jobId.in_(jobs))
    await _delete(
        session,
        ConsolidationJob,
        ConsolidationJob.userId == user_id,
        ConsolidationJob.project == project,
        ConsolidationJob.id.in_(jobs),
    )


async def other_project_sessions(
    session: AsyncSession, *, user_id: str, project: str | None, session_ids: list[str]
) -> set[str]:
    """Which of *session_ids* span another project in memory. The gateway asks, before it erases
    its own per-session summaries, because a summary names a session across projects and must
    outlive the removal of just one project's share of it."""
    return set(await session.scalars(_other_project_sessions(user_id, project, session_ids)))


def _add(counts: dict[str, int], more: dict[str, int]) -> None:
    for table, count in more.items():
        counts[table] = counts.get(table, 0) + count


async def remove(
    session: AsyncSession, *, user_id: str, project: str | None, session_ids: list[str]
) -> dict[str, int]:
    await lock_for_erase(session, user_id)
    doomed, relations = await _closure(
        session, user_id=user_id, project=project, session_ids=session_ids
    )
    doomed_rows = select(SessionMemory.id).where(
        SessionMemory.userId == user_id, SessionMemory.id.in_(sorted(doomed))
    )
    await restatement.hand_over(session, user_id, doomed_rows)
    models = (MemoryConcept, MemoryEntityMention, SessionMemoryChunk)
    counts = dict.fromkeys(
        (
            "memory_agent_report",
            "memory_label_stat",
            "memory_injection_signal",
            "memory_injection_query",
            "memory_relation",
            *(model.__tablename__ for model in models),
            "memory_injection_event",
            "consolidation_job_progress",
            "consolidation_job",
            "subagent_turn_fact_run",
            "session_memory",
            "session_memory_archive",
            "memory_capture_turn",
        ),
        0,
    )
    events = select(MemoryInjectionEvent.id).where(
        MemoryInjectionEvent.userId == user_id,
        MemoryInjectionEvent.project == project,
        MemoryInjectionEvent.sessionId.in_(session_ids),
    )
    project_events = select(MemoryInjectionEvent.id).where(
        MemoryInjectionEvent.userId == user_id, MemoryInjectionEvent.project == project
    )
    protected_events = select(MemoryInjectionEvent.id).where(
        MemoryInjectionEvent.userId == user_id,
        MemoryInjectionEvent.project.is_distinct_from(project),
    )
    empty_memories = select(SessionMemory.id).where(
        SessionMemory.userId == user_id, SessionMemory.project == project, false()
    )
    provider = extensions.erasure_provider()
    _add(
        counts,
        await provider.erase_for_memories(
            session,
            user_id=user_id,
            memory_ids=empty_memories,
            event_ids=events,
            protected_event_ids=protected_events,
        ),
    )
    counts["memory_injection_signal"] += await _delete(
        session, MemoryInjectionSignal, MemoryInjectionSignal.eventId.in_(events)
    )
    counts["memory_injection_query"] = await memory_injection_query.delete_for_sessions(
        session, user_id=user_id, project=project, session_ids=session_ids, event_ids=events
    )
    touched: set[tuple[str, int]] = set()
    iterator = iter(sorted(doomed))
    while batch := list(islice(iterator, BATCH)):
        memories = select(SessionMemory.id).where(
            SessionMemory.userId == user_id,
            SessionMemory.project == project,
            SessionMemory.id.in_(batch),
        )
        counts["memory_agent_report"] += await agent_report.delete_for_scope(
            session, user_id=user_id, memory_ids=memories, project=project
        )
        _add(
            counts,
            await provider.erase_for_memories(
                session,
                user_id=user_id,
                memory_ids=memories,
                event_ids=events,
                protected_event_ids=protected_events,
            ),
        )
        counts["memory_label_stat"] += await _delete(
            session,
            MemoryLabelStat,
            MemoryLabelStat.userId == user_id,
            MemoryLabelStat.scopeKind.in_(MEMORY_SCOPE_KINDS),
            MemoryLabelStat.scopeKey.in_(
                select(sql_cast(SessionMemory.id, String)).where(
                    SessionMemory.userId == user_id,
                    SessionMemory.project == project,
                    SessionMemory.id.in_(batch),
                )
            ),
        )
        counts["memory_injection_signal"] += await _delete(
            session,
            MemoryInjectionSignal,
            MemoryInjectionSignal.eventId.in_(project_events),
            MemoryInjectionSignal.memoryId.in_(memories),
        )
        removed, entities = await delete_mentions(
            session,
            MemoryEntityMention.userId == user_id,
            MemoryEntityMention.memoryId.in_(memories),
        )
        counts["memory_entity_mention"] += removed
        touched |= entities
        for model in (MemoryConcept, SessionMemoryChunk):
            project_guard = (
                (SessionMemoryChunk.project == project,) if model is SessionMemoryChunk else ()
            )
            counts[model.__tablename__] += await _delete(
                session,
                model,
                model.userId == user_id,
                model.memoryId.in_(memories),
                *project_guard,
            )
    counts["memory_injection_event"] = await _delete(
        session,
        MemoryInjectionEvent,
        MemoryInjectionEvent.userId == user_id,
        MemoryInjectionEvent.project == project,
        MemoryInjectionEvent.id.in_(events),
    )
    # Jobs identify a session across projects: never remove another project's work.
    other_sessions = _other_project_sessions(user_id, project, session_ids)
    jobs = select(ConsolidationJob.id).where(
        ConsolidationJob.userId == user_id,
        ConsolidationJob.project == project,
        ConsolidationJob.sessionId.in_(session_ids),
        ConsolidationJob.sessionId.not_in(other_sessions),
    )
    counts["consolidation_job_progress"] = await _delete(
        session, ConsolidationJobProgress, ConsolidationJobProgress.jobId.in_(jobs)
    )
    counts["consolidation_job"] = await _delete(
        session,
        ConsolidationJob,
        ConsolidationJob.userId == user_id,
        ConsolidationJob.project == project,
        ConsolidationJob.id.in_(jobs),
    )
    iterator = iter(sorted(doomed))
    while batch := list(islice(iterator, BATCH)):
        counts["subagent_turn_fact_run"] += await subagent_turn_fact_run.delete_runs_of_reports(
            session, user_id, batch
        )
        counts["session_memory"] += await _delete(
            session,
            SessionMemory,
            SessionMemory.userId == user_id,
            SessionMemory.project == project,
            SessionMemory.id.in_(batch),
        )
    counts["session_memory_archive"] = await _delete(
        session,
        SessionMemoryArchive,
        SessionMemoryArchive.userId == user_id,
        SessionMemoryArchive.project == project,
        SessionMemoryArchive.sessionId.in_(session_ids),
    )
    counts["memory_capture_turn"] = await _delete(
        session,
        MemoryCaptureTurn,
        MemoryCaptureTurn.userId == user_id,
        MemoryCaptureTurn.project == project,
        MemoryCaptureTurn.sessionId.in_(session_ids),
    )
    excerpts = await provider.erase_for_sessions(
        session, user_id=user_id, project=project, session_ids=session_ids
    )
    if extensions.get_erasure() is not None:
        counts[UsefulnessToolExcerpt.__tablename__] = excerpts
    # Last, because both graph steps take the exclusive graph lock. See repositories/graph.py.
    iterator = iter(sorted(relations))
    while batch := list(islice(iterator, BATCH)):
        removed, endpoints = await delete_relations(
            session, MemoryRelation.userId == user_id, MemoryRelation.id.in_(batch)
        )
        counts["memory_relation"] += removed
        touched |= endpoints
    # After the relation delete, so that a deleted relation does not keep its endpoints.
    await reconcile_entities(session, touched)
    return counts
