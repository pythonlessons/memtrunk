"""The statements of the turns that wait behind a closed Deep memory switch.

A job is parked when it is ``pending`` with the reason ``gate_off``. No digest covers its turns
while the switch is closed, so retention expires them on their age alone
(``ingestion/parked_expiry.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from typing import Final

from sqlalchemy import ColumnElement, and_, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.models import ConsolidationJob, MemoryCaptureTurn, SessionMemory
from .session_memory import _delete_doomed_batch, _expiry_clause

SESSIONS_PER_STATEMENT: Final = 500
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
            _expiry_clause(cutoff_iso, grace_cutoff_iso),
            ~_capture_turn_exists(),
        )
        .group_by(ConsolidationJob.id, SessionMemory.project)
        .order_by(ConsolidationJob.userId, ConsolidationJob.id)
    )
    async with sm() as session:
        return [
            OldTurns(ParkedJob(row[0], row[1], row[2], row[3]), row[4], row[5])
            for row in await session.execute(stmt)
        ]


def _unread_turns(user_id: str, session_ids: Sequence[str]) -> ColumnElement[bool]:
    return and_(
        SessionMemory.userId == user_id,
        SessionMemory.sessionId.in_(session_ids),
        SessionMemory.tier == "working",
        SessionMemory.consolidatedAt.is_(None),
    )


async def parked_projects(
    session: AsyncSession, *, user_id: str, session_ids: Sequence[str]
) -> dict[str, str | None]:
    """The project of the oldest unread turn of each session, the one that the queue gates on. A
    session with no unread turn is absent."""
    projects: dict[str, str | None] = {}
    for chunk in batched(session_ids, SESSIONS_PER_STATEMENT):
        ranked = (
            select(
                SessionMemory.sessionId.label("session_id"),
                SessionMemory.project.label("project"),
                func.row_number()
                .over(
                    partition_by=SessionMemory.sessionId,
                    order_by=(SessionMemory.ts, SessionMemory.id),
                )
                .label("rn"),
            )
            .where(_unread_turns(user_id, chunk))
            .subquery()
        )
        stmt = select(ranked.c.session_id, ranked.c.project).where(ranked.c.rn == 1)
        projects |= {row.session_id: row.project for row in await session.execute(stmt)}
    return projects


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
        _unread_turns(user_id, session_ids),
        SessionMemory.project.is_(None) if project is None else SessionMemory.project == project,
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
    commits."""
    clause = _expired(
        user_id, session_ids, project, cutoff_iso=cutoff_iso, grace_cutoff_iso=grace_cutoff_iso
    )
    return await _delete_doomed_batch(session, clause, limit, archive=archive)
