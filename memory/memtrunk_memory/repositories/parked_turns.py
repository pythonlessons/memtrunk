"""The statements of the turns that wait behind a closed Deep memory switch.

A job is parked when it is ``pending`` with the reason ``gate_off``. No digest covers its turns
while the switch is closed, so retention expires them on their age alone
(``ingestion/parked_expiry.py``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched

from sqlalchemy import ColumnElement, and_, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.models import ConsolidationJob, MemoryCaptureTurn, SessionMemory
from .session_memory import _delete_doomed_batch, _expiry_clause
from .unread_turns import (
    IDS_PER_STATEMENT,
    SESSIONS_PER_STATEMENT,
    loose_places,
    unread_turns,
)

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
    jobs of one user together. A sweep with nothing old runs one statement and reads no gate.

    *cutoff_iso* is the latest cutoff of any scope. The caller applies the cutoff of each scope to
    ``oldest_ts``. The project of a turn is the one that it belongs to. Only the sessions with an
    old turn that has no project need the pass that places it (``unread_turns.loose_places``).
    """
    expires = and_(_expiry_clause(cutoff_iso, grace_cutoff_iso), ~_capture_turn_exists())
    stmt = (
        select(
            ConsolidationJob.id,
            ConsolidationJob.userId,
            ConsolidationJob.sessionId,
            ConsolidationJob.project,
            SessionMemory.project,
            func.min(SessionMemory.ts),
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
            expires,
        )
        .group_by(ConsolidationJob.id, SessionMemory.project)
        .order_by(ConsolidationJob.userId, ConsolidationJob.id)
    )
    oldest: dict[tuple[ParkedJob, str | None], str] = {}
    loose: dict[str, dict[str, ParkedJob]] = defaultdict(dict)
    async with sm() as session:
        for row in await session.execute(stmt):
            job = ParkedJob(row[0], row[1], row[2], row[3])
            if row[4] is None:
                loose[job.userId][job.sessionId] = job
            else:
                oldest[job, row[4]] = row[5]
        for user_id, jobs in loose.items():
            for chunk in batched(jobs, SESSIONS_PER_STATEMENT):
                places = await loose_places(session, user_id=user_id, session_ids=chunk)
                placed = {turn_id: owner for turn_id, _, owner in places}
                stmt_old = select(
                    SessionMemory.id, SessionMemory.sessionId, SessionMemory.ts
                ).where(unread_turns(user_id, chunk), SessionMemory.project.is_(None), expires)
                for turn_id, session_id, ts in await session.execute(stmt_old):
                    key = jobs[session_id], placed.get(turn_id)
                    oldest[key] = min(ts, oldest.get(key, ts))
    return [OldTurns(job, project, ts) for (job, project), ts in oldest.items()]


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
    """Store the gated project on the parked jobs of *job_ids* that have no counted failure. On the
    others, ``project`` names the failing project. The caller commits."""
    for chunk in batched(job_ids, SESSIONS_PER_STATEMENT):
        await session.execute(
            update(ConsolidationJob)
            .where(ConsolidationJob.id.in_(chunk), _PARKED, ConsolidationJob.attempts == 0)
            .values(project=project)
        )


def _expired(
    user_id: str,
    session_ids: Sequence[str],
    *,
    cutoff_iso: str,
    grace_cutoff_iso: str | None,
) -> ColumnElement[bool]:
    """The normal expiry rule over the unread turns of parked sessions.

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
        user_id, session_ids, cutoff_iso=cutoff_iso, grace_cutoff_iso=grace_cutoff_iso
    )
    places = await loose_places(session, user_id=user_id, session_ids=session_ids)
    deleted = 0
    loose = [turn_id for turn_id, _, owner in places if owner == project]
    for chunk in batched(loose, IDS_PER_STATEMENT):
        chosen = and_(clause, SessionMemory.id.in_(chunk))
        deleted += await _delete_doomed_batch(session, chosen, limit - deleted, archive=archive)
        if deleted >= limit:
            return deleted
    if project is None:
        return deleted
    if deleted:
        places = await loose_places(session, user_id=user_id, session_ids=session_ids)
    needed = {session_id for _, session_id, owner in places if owner == project}
    own = and_(clause, SessionMemory.project == project, SessionMemory.sessionId.not_in(needed))
    return deleted + await _delete_doomed_batch(session, own, limit - deleted, archive=archive)
