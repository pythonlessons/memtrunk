"""Owner/project session erasure; the caller owns the single transaction.

``session_lineage`` chooses the rows and refuses a set that must not go. Every id set that grows
with the session is one bind parameter. See ``id_sets``.
"""

from itertools import batched
from typing import Any, Final, cast

from sqlalchemy import CursorResult, Select, String, delete, false, func, select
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
    SessionMemory,
    SessionMemoryArchive,
    SessionMemoryChunk,
    UsefulnessToolExcerpt,
)
from . import agent_report, memory_injection_query, restatement, subagent_turn_fact_run
from .erase_guard import lock_for_erase
from .graph import delete_mentions, reconcile_entities, release_relations
from .id_sets import id_select, plan_with_values
from .label_stat import MEMORY_SCOPE_KINDS
from .session_lineage import SessionErasureConflict, closure

BATCH: Final = 5000  # the memory rows of one delete statement
__all__ = [
    "SessionErasureConflict",
    "delete_project_rows",
    "inventory",
    "other_project_sessions",
    "remove",
]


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
    await plan_with_values(session)
    doomed = sorted(
        await closure(session, user_id=user_id, project=project, session_ids=session_ids)
    )
    doomed_rows = select(SessionMemory.id).where(
        SessionMemory.userId == user_id, SessionMemory.id.in_(id_select(session, doomed))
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
    for batch in batched(doomed, BATCH):
        in_batch = SessionMemory.id.in_(id_select(session, batch))
        memories = select(SessionMemory.id).where(
            SessionMemory.userId == user_id, SessionMemory.project == project, in_batch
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
                    SessionMemory.userId == user_id, SessionMemory.project == project, in_batch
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
    for batch in batched(doomed, BATCH):
        counts["subagent_turn_fact_run"] += await subagent_turn_fact_run.delete_runs_of_reports(
            session, user_id, id_select(session, batch)
        )
        counts["session_memory"] += await _delete(
            session,
            SessionMemory,
            SessionMemory.userId == user_id,
            SessionMemory.project == project,
            SessionMemory.id.in_(id_select(session, batch)),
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
    counts["memory_relation"], endpoints = await release_relations(session, user_id, doomed)
    # After the relations, so that a deleted relation does not keep its endpoints.
    await reconcile_entities(session, touched | endpoints)
    return counts
