"""The statements of the turns that wait behind a closed Deep memory switch.

A job is parked when it is ``pending`` with the reason ``gate_off``. No digest covers its turns
while the switch is closed, so retention expires them on their age alone
(``ingestion/parked_expiry.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched

from sqlalchemy import ColumnElement, and_, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import aliased

from ..shared.models import ConsolidationJob, MemoryCaptureTurn, SessionMemory
from .session_memory import _delete_doomed_batch, _expiry_clause
from .unread_turns import SESSIONS_PER_STATEMENT, turn_project, unread_turns

_PARKED = and_(ConsolidationJob.status == "pending", ConsolidationJob.lastDeferReason == "gate_off")


@dataclass(frozen=True, slots=True)
class ParkedJob:
    id: int
    userId: str
    sessionId: str
    project: str | None


@dataclass(frozen=True, slots=True)
class OldTurns:
    """The old unread turns of one project in the session of a parked job."""

    job: ParkedJob
    project: str | None
    oldest_ts: str


def _capture_turn_exists() -> ColumnElement[bool]:
    return (
        select(MemoryCaptureTurn.id)
        .where(MemoryCaptureTurn.id == SessionMemory.sessionContentId)
        .exists()
    )


async def old_parked_turns(
    sm: async_sessionmaker[AsyncSession], *, cutoff_iso: str, grace_cutoff_iso: str | None
) -> list[OldTurns]:
    """Each parked session that holds a turn which expires before *cutoff_iso*, by project, the
    jobs of one user together. One statement, so a sweep with nothing old reads no gate.

    *cutoff_iso* is the latest cutoff of any scope. The caller applies the cutoff of each scope to
    ``oldest_ts``.
    """
    turns = (
        select(
            ConsolidationJob.id,
            ConsolidationJob.userId,
            ConsolidationJob.sessionId,
            ConsolidationJob.project.label("job_project"),
            turn_project().label("project"),
            SessionMemory.ts,
        )
        .join(
            SessionMemory,
            and_(
                SessionMemory.userId == ConsolidationJob.userId,
                SessionMemory.sessionId == ConsolidationJob.sessionId,
            ),
        )
        .where(
            _PARKED,
            SessionMemory.tier == "working",
            SessionMemory.consolidatedAt.is_(None),
            _expiry_clause(cutoff_iso, grace_cutoff_iso),
            ~_capture_turn_exists(),
        )
        .subquery()
    )
    stmt = (
        select(
            turns.c.id,
            turns.c.userId,
            turns.c.sessionId,
            turns.c.job_project,
            turns.c.project,
            func.min(turns.c.ts),
        )
        .group_by(
            turns.c.id, turns.c.userId, turns.c.sessionId, turns.c.job_project, turns.c.project
        )
        .order_by(turns.c.userId, turns.c.id)
    )
    async with sm() as session:
        return [
            OldTurns(ParkedJob(row[0], row[1], row[2], row[3]), row[4], row[5])
            for row in await session.execute(stmt)
        ]


async def wake(session: AsyncSession, job_ids: Sequence[int], *, now: str) -> None:
    """Make the parked jobs of *job_ids* due, with no reason. The caller commits."""
    for chunk in batched(job_ids, SESSIONS_PER_STATEMENT):
        await session.execute(
            update(ConsolidationJob)
            .where(ConsolidationJob.id.in_(chunk), _PARKED)
            .values(
                lastDeferReason=None,
                lastDeferAt=None,
                deferrals=0,
                nextAttemptAt=now,
                updatedAt=now,
            )
        )


async def store_project(
    session: AsyncSession, job_ids: Sequence[int], *, project: str | None
) -> None:
    """Store the gated project on the parked jobs of *job_ids*. The caller commits."""
    for chunk in batched(job_ids, SESSIONS_PER_STATEMENT):
        await session.execute(
            update(ConsolidationJob)
            .where(ConsolidationJob.id.in_(chunk), _PARKED)
            .values(project=project)
        )


def _unread_unattributed(user_id: str, project: str) -> ColumnElement[bool]:
    """Whether the session of the row holds an unread turn with no project that belongs to
    *project*."""
    other = aliased(SessionMemory)
    owner = turn_project(other)
    return (
        select(other.id)
        .where(
            other.userId == user_id,
            other.sessionId == SessionMemory.sessionId,
            other.tier == "working",
            other.consolidatedAt.is_(None),
            other.project.is_(None),
            owner == project,
        )
        .correlate(SessionMemory)
        .exists()
    )


def _expired(
    user_id: str,
    session_ids: Sequence[str],
    project: str | None,
    *,
    cutoff_iso: str,
    grace_cutoff_iso: str | None,
) -> ColumnElement[bool]:
    """The normal expiry rule over the unread turns of parked sessions, of one project.

    A turn whose capture turn still exists stays. Without this, enrichment would make its memory
    row again, and the next sweep would delete it again.
    """
    still_parked = (
        select(ConsolidationJob.id)
        .where(
            ConsolidationJob.userId == SessionMemory.userId,
            ConsolidationJob.sessionId == SessionMemory.sessionId,
            _PARKED,
        )
        .exists()
    )
    return and_(
        _expiry_clause(cutoff_iso, grace_cutoff_iso),
        unread_turns(user_id, session_ids),
        turn_project().is_(None) if project is None else turn_project() == project,
        still_parked,
        ~_capture_turn_exists(),
    )


async def delete_parked_turns(
    session: AsyncSession,
    *,
    user_id: str,
    session_ids: Sequence[str],
    project: str | None,
    cutoff_iso: str,
    grace_cutoff_iso: str | None,
    limit: int,
    archive: bool,
) -> int:
    """Delete at most *limit* expired turns of at most ``SESSIONS_PER_STATEMENT`` parked sessions.
    With *archive* each one first goes to the archive. Returns the rows deleted. The caller
    commits.

    The turns with no project go first. A turn of *project* stays while such a turn of its session
    still belongs to the project through it. Else that turn would pass to an earlier project.
    """
    clause = _expired(
        user_id, session_ids, project, cutoff_iso=cutoff_iso, grace_cutoff_iso=grace_cutoff_iso
    )
    if project is None:
        return await _delete_doomed_batch(session, clause, limit, archive=archive)
    loose = and_(clause, SessionMemory.project.is_(None))
    deleted = await _delete_doomed_batch(session, loose, limit, archive=archive)
    if deleted >= limit:
        return deleted
    own = and_(clause, SessionMemory.project == project, ~_unread_unattributed(user_id, project))
    return deleted + await _delete_doomed_batch(session, own, limit - deleted, archive=archive)
