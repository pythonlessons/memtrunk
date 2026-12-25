"""The later chances of a dead consolidation job: the read of the due ones and their revive."""

from __future__ import annotations

from typing import Any, Final, cast

from sqlalchemy import ColumnElement, CursorResult, and_, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.models import ConsolidationJob
from ..shared.platform import clock

# A requeue, new turns and a success give the job all its later chances again. A success of another
# project than the failing one does not.
NO_REVIVES: Final[dict[str, Any]] = {"reviveCount": 0, "deadAt": None, "reviveNotBefore": None}


def _due(now: str, revive_max: int) -> ColumnElement[bool]:
    """A dead job with a chance left whose delay is over. A job that died before the columns
    existed has no time of a next chance, so it is due."""
    return and_(
        ConsolidationJob.status == "dead",
        ConsolidationJob.reviveCount < revive_max,
        or_(ConsolidationJob.reviveNotBefore.is_(None), ConsolidationJob.reviveNotBefore <= now),
    )


async def has_revivable(sm: async_sessionmaker[AsyncSession], *, now: str, revive_max: int) -> bool:
    """True when :func:`revive_dead` would revive a job at *now*. It changes nothing."""
    if revive_max <= 0:
        return False
    stmt = select(ConsolidationJob.id).where(_due(now, revive_max)).limit(1)
    async with sm() as session:
        return await session.scalar(stmt) is not None


async def revive_dead(
    sm: async_sessionmaker[AsyncSession], *, now: str, revive_max: int, limit: int
) -> int:
    """Return at most *limit* due dead jobs to ``pending``, the oldest death first. Returns the
    number of revived jobs.

    ``attempts`` stays as it is, and ``reviveCount`` rises. On PostgreSQL the read locks its rows
    and skips locked ones, so two workers never revive one job two times. The update checks the
    status again for a database without row locks.
    """
    if revive_max <= 0:
        return 0
    async with sm() as session:
        due = (
            select(ConsolidationJob.id)
            .where(_due(now, revive_max))
            .order_by(
                func.coalesce(ConsolidationJob.deadAt, ConsolidationJob.updatedAt),
                ConsolidationJob.id,
            )
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
        if not (ids := list(await session.scalars(due))):
            return 0
        result = await session.execute(
            update(ConsolidationJob)
            .where(ConsolidationJob.id.in_(ids), ConsolidationJob.status == "dead")
            .values(
                status="pending",
                reviveCount=ConsolidationJob.reviveCount + 1,
                reviveNotBefore=None,
                nextAttemptAt=now,
                updatedAt=now,
            )
        )
        await session.commit()
    return cast(CursorResult[Any], result).rowcount or 0


async def requeue(sm: async_sessionmaker[AsyncSession], job_id: int) -> bool:
    """Requeue a dead-lettered job (dead -> pending, attempts -> 0). Returns whether a
    dead row was actually requeued (False if the id is absent or not dead)."""
    async with sm() as session:
        result = await session.execute(
            update(ConsolidationJob)
            .where(ConsolidationJob.id == job_id, ConsolidationJob.status == "dead")
            .values(
                status="pending",
                attempts=0,
                nextAttemptAt=clock.now_iso(),
                lastError=None,
                claimedAt=None,
                claimedBy=None,
                updatedAt=clock.now_iso(),
                **NO_REVIVES,
            )
        )
        await session.commit()
    return (cast(CursorResult[Any], result).rowcount or 0) > 0
