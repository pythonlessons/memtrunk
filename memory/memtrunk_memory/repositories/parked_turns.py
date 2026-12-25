"""The statements of the turns that wait behind a closed Deep memory switch.

A job is parked when it is ``pending`` with the reason ``gate_off``. No digest covers its turns
while the switch is closed, so retention expires them on their age alone
(``ingestion/parked_expiry.py``).
"""

from __future__ import annotations

import random
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import batched
from typing import Any, Final, TypeVar

from sqlalchemy import ColumnElement, Select, and_, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.models import ConsolidationJob, MemoryCaptureTurn, SessionMemory
from ..shared.platform.logs import logger
from .session_memory import _delete_doomed_batch, _expiry_clause
from .unread_turns import (
    IDS_PER_STATEMENT,
    SESSIONS_PER_STATEMENT,
    loose_places,
    unread_turns,
)

_PARKED = and_(ConsolidationJob.status == "pending", ConsolidationJob.lastDeferReason == "gate_off")
# A database that is down fails each read, and each one can wait for the statement timeout.
_FAILURES_IN_A_ROW: Final = 5

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class ParkedJob:
    id: int
    userId: str
    sessionId: str
    project: str | None


@dataclass(frozen=True, slots=True)
class OldTurns:
    """The old unread turns of one project in the session of a parked job. With *loose* they are the
    turns with no project, before a read gave the project that they belong to."""

    job: ParkedJob
    project: str | None
    oldest_ts: str
    loose: bool = False


def _capture_turn_exists() -> ColumnElement[bool]:
    return (
        select(MemoryCaptureTurn.id)
        .where(MemoryCaptureTurn.id == SessionMemory.sessionContentId)
        .exists()
    )


def _log_failed_read(exc: Exception) -> None:
    logger.warn(f"[MemoryEnrichment] parked turns kept, read failed: {type(exc).__name__}")


async def _each_user(
    user_ids: Sequence[str], read: Callable[[str], Awaitable[_T]], *, deadline: float
) -> list[_T]:
    """Run *read* for each user. A failed read skips that user. The reads end after
    ``_FAILURES_IN_A_ROW`` failures in a row, and at *deadline*. The order is random, so the same
    failing users do not end the reads of the others in each sweep."""
    results: list[_T] = []
    in_a_row = 0
    for user_id in random.sample(user_ids, len(user_ids)):
        if in_a_row >= _FAILURES_IN_A_ROW or time.monotonic() >= deadline:
            break
        try:
            results.append(await read(user_id))
        except Exception as exc:  # noqa: BLE001 - a failed read expires nothing
            _log_failed_read(exc)
            in_a_row += 1
        else:
            in_a_row = 0
    return results


async def _old_rows(
    sm: async_sessionmaker[AsyncSession], stmt: Select[Any], user_id: str | None = None
) -> Sequence[Any]:
    if user_id is not None:
        stmt = stmt.where(ConsolidationJob.userId == user_id)
    async with sm() as session:
        return (await session.execute(stmt)).all()


async def _rows_of_all(
    sm: async_sessionmaker[AsyncSession],
    stmt: Select[Any],
    *,
    deadline: float,
    failures: list[Exception],
) -> list[Any]:
    """The rows of *stmt* for each user. When one statement for all users fails, it runs for one
    user at a time. Its error goes to *failures* when a user stays unread."""
    try:
        return list(await _old_rows(sm, stmt))
    except Exception as exc:  # noqa: BLE001 - the reads of one user each follow
        _log_failed_read(exc)
        first = exc
    try:
        async with sm() as session:
            users = select(ConsolidationJob.userId).where(_PARKED).distinct()
            user_ids = list(await session.scalars(users))
    except Exception as exc:  # noqa: BLE001 - a failed read expires nothing
        _log_failed_read(exc)
        failures.append(first)
        return []
    read = partial(_old_rows, sm, stmt)
    found = await _each_user(user_ids, read, deadline=deadline)
    if len(found) < len(user_ids):
        failures.append(first)
    return [row for rows in found for row in rows]


def _old_expiry(cutoff_iso: str, grace_cutoff_iso: str | None) -> ColumnElement[bool]:
    return and_(_expiry_clause(cutoff_iso, grace_cutoff_iso), ~_capture_turn_exists())


async def _old_loose(
    sm: async_sessionmaker[AsyncSession],
    jobs: dict[str, ParkedJob],
    expires: ColumnElement[bool],
    user_id: str,
) -> list[OldTurns]:
    """The old turns with no project of one user, by job and the project that each belongs to.
    *jobs* are the parked jobs of the user by session."""
    oldest: dict[tuple[ParkedJob, str | None], str] = {}
    async with sm() as session:
        for chunk in batched(jobs, SESSIONS_PER_STATEMENT):
            places = await loose_places(session, user_id=user_id, session_ids=chunk)
            placed = {turn_id: owner for turn_id, _, owner in places}
            stmt = select(SessionMemory.id, SessionMemory.sessionId, SessionMemory.ts).where(
                unread_turns(user_id, chunk), SessionMemory.project.is_(None), expires
            )
            for turn_id, session_id, ts in await session.execute(stmt):
                key = jobs[session_id], placed.get(turn_id)
                oldest[key] = min(ts, oldest.get(key, ts))
    return [OldTurns(job, project, ts) for (job, project), ts in oldest.items()]


@dataclass(slots=True)
class LooseReads:
    """The reads of one sweep that place the turns with no project, one user at a time. The error
    of a failed one goes to *failures*. After ``_FAILURES_IN_A_ROW`` failures in a row the reads
    have ``ended``, and the caller starts no more."""

    sm: async_sessionmaker[AsyncSession]
    cutoff_iso: str
    grace_cutoff_iso: str | None
    failures: list[Exception]
    in_a_row: int = 0

    @property
    def ended(self) -> bool:
        return self.in_a_row >= _FAILURES_IN_A_ROW

    async def of_user(
        self, user_id: str, jobs: Sequence[ParkedJob]
    ) -> tuple[list[OldTurns], Exception | None]:
        """The old turns with no project of the parked *jobs* of one user, by the project that
        each belongs to, and the error of a failed read. The caller logs it."""
        if not jobs:
            return [], None
        by_session = {job.sessionId: job for job in jobs}
        expires = _old_expiry(self.cutoff_iso, self.grace_cutoff_iso)
        try:
            found = await _old_loose(self.sm, by_session, expires, user_id)
        except Exception as exc:  # noqa: BLE001 - a failed read expires nothing
            self.failures.append(exc)
            self.in_a_row += 1
            return [], exc
        self.in_a_row = 0
        return found, None


async def old_parked_turns(
    sm: async_sessionmaker[AsyncSession],
    *,
    cutoff_iso: str,
    grace_cutoff_iso: str | None,
    deadline: float,
    failures: list[Exception],
) -> list[OldTurns]:
    """Each parked session that holds a turn which expires before *cutoff_iso*, by project, the
    jobs of one user together. A sweep with nothing old runs one statement and reads no gate.

    *cutoff_iso* is the latest cutoff of any scope. The caller applies the cutoff of each scope to
    ``oldest_ts``. The turns with no project of a session are one entry with ``loose``, and
    ``LooseReads`` gives their projects.

    A failed read leaves out its user, and its error goes to *failures*. The reads of one user
    each end at *deadline*, a time of ``time.monotonic``.
    """
    expires = _old_expiry(cutoff_iso, grace_cutoff_iso)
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
    turns = [
        OldTurns(ParkedJob(row[0], row[1], row[2], row[3]), row[4], row[5], loose=row[4] is None)
        for row in await _rows_of_all(sm, stmt, deadline=deadline, failures=failures)
    ]
    return sorted(turns, key=lambda old: (old.job.userId, old.job.id))


async def left_to_the_normal_expiry(
    session: AsyncSession,
    *,
    user_id: str,
    session_ids: Sequence[str],
    cutoff_iso: str,
    grace_cutoff_iso: str | None,
) -> list[tuple[str, str, str]]:
    """(session, project, oldest ts) of the turns of a project in the sessions that the normal
    expiry deletes, with consolidation on, before *cutoff_iso*."""
    found: list[tuple[str, str, str]] = []
    for chunk in batched(session_ids, SESSIONS_PER_STATEMENT):
        stmt = (
            select(SessionMemory.sessionId, SessionMemory.project, func.min(SessionMemory.ts))
            .where(
                SessionMemory.userId == user_id,
                SessionMemory.sessionId.in_(chunk),
                SessionMemory.project.is_not(None),
                _expiry_clause(cutoff_iso, grace_cutoff_iso, require_digest=True),
            )
            .group_by(SessionMemory.sessionId, SessionMemory.project)
        )
        found += [(row[0], row[1], row[2]) for row in await session.execute(stmt)]
    return found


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
    loose: bool,
    cutoff_iso: str,
    grace_cutoff_iso: str | None,
    limit: int,
    archive: bool,
) -> int:
    """Delete at most *limit* expired turns of at most ``SESSIONS_PER_STATEMENT`` parked sessions:
    with *loose* the turns with no project that belong to *project*, else the turns of *project*.
    With *archive* each one first goes to the archive. Returns the rows deleted. The caller
    commits.

    The caller drains the turns with no project first. A turn of *project* stays while such a turn
    of its session still belongs to the project through it. Else that turn would pass to an earlier
    project.

    A call deletes one batch, and a transaction holds one call. The batch delete takes the graph
    lock at its end, and no delete may follow that lock (``repositories/graph.py``).
    """
    clause = _expired(
        user_id, session_ids, cutoff_iso=cutoff_iso, grace_cutoff_iso=grace_cutoff_iso
    )
    places = await loose_places(session, user_id=user_id, session_ids=session_ids)
    owned = [(turn_id, session_id) for turn_id, session_id, owner in places if owner == project]
    if loose:
        # The ids of each chunk come first, so that the one batch takes them all.
        chosen: list[int] = []
        for chunk in batched(owned, IDS_PER_STATEMENT):
            ids = [turn_id for turn_id, _ in chunk]
            found = select(SessionMemory.id).where(clause, SessionMemory.id.in_(ids))
            chosen += await session.scalars(found.limit(limit - len(chosen)))
            if len(chosen) >= limit:
                break
        batch = and_(clause, SessionMemory.id.in_(chosen))
    else:
        needed = {session_id for _, session_id in owned}
        batch = and_(
            clause, SessionMemory.project == project, SessionMemory.sessionId.not_in(needed)
        )
    return await _delete_doomed_batch(session, batch, limit, archive=archive)
