"""Read views of the consolidation queue: the dead letters, the counts and the gate health.

``consolidation_jobs`` re-exports these names, so callers and tests import them from there.
"""

from __future__ import annotations

from typing import Any, Final

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.models import ConsolidationJob

# deliberate: the system chose to skip this tick on purpose (a policy/cap, not a
#   defect) — gate_off (memoryConsolidationEnabled=false), budget_cap (over the daily
#   digest spend cap) and user_memory_off (the user's memory is hard off) are all working
#   as designed.
# fault: something failed while trying to make progress (a lookup error, no
#   summarizer available, a gateway-class summarizer failure, a mid-operation DB
#   connection loss, a worker-side statement timeout, or an item that stopped
#   progressing at all) — the signal an admin alert should watch.
# neutral: no judgement either way — cancelled is a shutdown artifact.
DEFER_KIND: Final[dict[str, str]] = {
    "gate_off": "deliberate",
    "user_memory_off": "deliberate",
    "budget_cap": "deliberate",
    "budget_error": "fault",
    "turn_load_error": "fault",
    "no_summarizer": "fault",
    "summarizer_unavailable": "fault",
    "connection_lost": "fault",
    "statement_timeout": "fault",
    "stalled": "fault",
    "cancelled": "neutral",
}


def _next_revive_at(job: ConsolidationJob, revive_max: int | None) -> str | None:
    """The time of the next automatic chance of a dead job, or None when no chance is left. A job
    that died before the column existed is due since its last update."""
    if revive_max is not None and job.reviveCount >= revive_max:
        return None
    return job.reviveNotBefore or job.updatedAt


async def list_dead(
    sm: async_sessionmaker[AsyncSession], *, limit: int = 100, revive_max: int | None = None
) -> list[dict[str, Any]]:
    """Dead-lettered jobs, newest-updated first (admin dead-letter view).

    Returns only routing metadata (never content): id, userId, sessionId, project,
    attempts, lastError (exception TYPE name), reviveCount, nextReviveAt, and the claim/timestamp
    fields.
    """
    stmt = (
        select(ConsolidationJob)
        .where(ConsolidationJob.status == "dead")
        .order_by(ConsolidationJob.updatedAt.desc(), ConsolidationJob.id.desc())
        .limit(limit)
    )
    async with sm() as session:
        rows = list((await session.scalars(stmt)).all())
    return [
        {
            "id": r.id,
            "userId": r.userId,
            "sessionId": r.sessionId,
            "project": r.project,
            "attempts": r.attempts,
            "lastError": r.lastError,
            "reviveCount": r.reviveCount,
            "nextReviveAt": _next_revive_at(r, revive_max),
            "claimedBy": r.claimedBy,
            "createdAt": r.createdAt,
            "updatedAt": r.updatedAt,
        }
        for r in rows
    ]


async def status_counts(sm: async_sessionmaker[AsyncSession]) -> dict[str, int]:
    """status -> row count across the whole queue (dead-letter view summary)."""
    stmt = select(ConsolidationJob.status, func.count()).group_by(ConsolidationJob.status)
    async with sm() as session:
        rows = (await session.execute(stmt)).all()
    return {status: count for status, count in rows}


async def consolidation_gate_health(sm: async_sessionmaker[AsyncSession]) -> dict[str, Any]:
    """Per-reason deferral counts + staleness signal across currently-PENDING jobs.
    Unlike :func:`status_counts`, this only looks at ``pending`` rows
    still carrying a ``lastDeferReason`` — i.e. a job stuck behind a gate/budget/
    fault skip right now, not every row ever deferred historically (``complete()``/
    ``fail()`` clear the three defer fields, so a completed or dead-lettered job
    never shows up here). ``"cancelled"`` never appears (release() never sets it).

    Returns ``{"byReason": {reason: {"count", "kind", "oldestDeferAt", "lastError"}},
    "oldestPendingCreatedAt": iso|None}``. ``kind`` is looked up from
    :data:`DEFER_KIND` (falling back to ``"fault"`` for a reason this build doesn't
    recognise, e.g. mid-deploy skew across blue-green colours). Three SELECTs in one
    session (mirrors ``embedder_health_view``'s multi-query-one-session shape) —
    this is a low-traffic settings-page read, not a hot path.
    """
    # Newest lastDeferError per reason, picked in SQL (ROW_NUMBER, as in
    # _CANDIDATE_CTE — portable, unlike PostgreSQL-only DISTINCT ON) so the query
    # returns one row per reason instead of every pending deferred row.
    ranked_errors = (
        select(
            ConsolidationJob.lastDeferReason.label("reason"),
            ConsolidationJob.lastDeferError.label("error"),
            func.row_number()
            .over(
                partition_by=ConsolidationJob.lastDeferReason,
                order_by=ConsolidationJob.lastDeferAt.desc(),
            )
            .label("rn"),
        )
        .where(
            ConsolidationJob.status == "pending",
            ConsolidationJob.lastDeferReason.is_not(None),
        )
        .subquery()
    )
    async with sm() as session:
        by_reason_rows = (
            await session.execute(
                select(
                    ConsolidationJob.lastDeferReason,
                    func.count(),
                    func.min(ConsolidationJob.lastDeferAt),
                )
                .where(
                    ConsolidationJob.status == "pending",
                    ConsolidationJob.lastDeferReason.is_not(None),
                )
                .group_by(ConsolidationJob.lastDeferReason)
            )
        ).all()
        error_rows = (
            await session.execute(
                select(ranked_errors.c.reason, ranked_errors.c.error).where(ranked_errors.c.rn == 1)
            )
        ).all()
        oldest_pending = await session.scalar(
            select(func.min(ConsolidationJob.createdAt)).where(ConsolidationJob.status == "pending")
        )
    last_error_by_reason: dict[str, str | None] = {reason: error for reason, error in error_rows}
    by_reason = {
        reason: {
            "count": count,
            "kind": DEFER_KIND.get(reason, "fault"),
            "oldestDeferAt": oldest_defer_at,
            "lastError": last_error_by_reason.get(reason),
        }
        for reason, count, oldest_defer_at in by_reason_rows
    }
    return {"byReason": by_reason, "oldestPendingCreatedAt": oldest_pending}
