"""A turn that waits behind a closed Deep memory switch expires by the normal retention rule.

With consolidation on, a turn expires only when a digest covers it. No digest covers a turn while
the switch of its project is closed. So the retention sweep handles these parked turns here.

An installation can hold many parked sessions, and most sweeps expire none of them. So one read
first finds the parked sessions that hold an old enough turn. The sweep reads the gate only for
those, one time for each user.

A job keeps the reason ``gate_off`` until its next claim, so a person can open the switch before
that. The sweep reads the gate again and wakes each of those jobs that can run a project now. A job
with no old turn waits for its next claim. Then each delete transaction reads the gate one more
time, under a lock of the mirror rows. A failed read means that nothing of that user expires in
this sweep. A failed delete ends the work of that user, and the other users go on. The sweep then
raises the first error of a failed read or delete. A failed read of a gate is only logged.

A session can hold turns of several projects. One sweep expires the old turns of each closed one.
A turn with no project expires with the project that it belongs to
(``repositories/unread_turns.py``). One that belongs to none is closed, because no digest can read
it. The turns with no project of a project expire first, in their own transactions.

Turns expire only for a switch of the project, or for the default that a project starts with. A
memory switch of the whole user, of the org or an admin forbid never expires a turn. With auth on,
a user with no mirror row keeps each turn.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import batched
from typing import cast

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import parked_turns
from ..repositories.unread_turns import unread_projects
from ..shared.platform.clock import now_iso
from ..shared.platform.logs import logger
from .consolidation_memory_gate import read_expiry_scope

DeleteBatch = Callable[[AsyncSession], Awaitable[int]]
# Runs a batch statement in committed transactions while the budget of the sweep lasts. It
# returns the rows deleted and whether the work is drained.
Drain = Callable[[DeleteBatch], Awaitable[tuple[int, bool]]]
# The retention cutoff of one (userId, project) scope, or None when nothing expires there.
CutoffOf = Callable[[tuple[str, str | None]], str | None]


@dataclass(frozen=True, slots=True)
class _Expiry:
    cutoff_of: CutoffOf
    grace_cutoff_iso: str | None
    archive: bool
    limit: int


def _due(
    old: Sequence[parked_turns.OldTurns], cutoff_of: CutoffOf
) -> dict[str, dict[parked_turns.ParkedJob, set[str | None]]]:
    """By user and job, the projects of the job with a turn older than the cutoff of its scope."""
    due: dict[str, dict[parked_turns.ParkedJob, set[str | None]]] = {}
    for turns in old:
        cutoff_iso = cutoff_of((turns.job.userId, turns.project))
        if cutoff_iso is not None and turns.oldest_ts < cutoff_iso:
            jobs = due.setdefault(turns.job.userId, {})
            jobs.setdefault(turns.job, set()).add(turns.project)
    return due


async def _wake_open(
    sm: async_sessionmaker[AsyncSession],
    user_id: str,
    jobs: Mapping[parked_turns.ParkedJob, set[str | None]],
) -> dict[str | None, list[str]]:
    """Wake the jobs that can run a project now. Return the sessions whose turns may expire, by
    project. *jobs* maps each job to the projects with an old turn."""
    closed: dict[str | None, list[str]] = defaultdict(list)
    async with sm() as session:
        if (scope := await read_expiry_scope(session, user_id)) is None:
            return closed
        unread = await unread_projects(
            session, user_id=user_id, session_ids=[job.sessionId for job in jobs]
        )
        opened: list[int] = []
        moved: dict[str | None, list[int]] = defaultdict(list)
        for job, old_projects in jobs.items():
            if not (projects := [group.project for group in unread.get(job.sessionId, ())]):
                continue
            runnable = [project for project in projects if scope.allows(project)]
            if not runnable and job.project != projects[0]:
                moved[projects[0]].append(job.id)
            expiring = [
                project
                for project in projects
                if project not in runnable and project in old_projects and scope.expires(project)
            ]
            for project in expiring:
                closed[project].append(job.sessionId)
            # A job stays parked while the sweep expires turns of it.
            if runnable and not expiring:
                opened.append(job.id)
        await parked_turns.wake(session, opened, now=now_iso())
        for project, job_ids in moved.items():
            await parked_turns.store_project(session, job_ids, project=project)
        await session.commit()
    return closed


async def _delete_batch(
    session: AsyncSession,
    *,
    user_id: str,
    session_ids: Sequence[str],
    project: str | None,
    loose: bool,
    cutoff_iso: str,
    expiry: _Expiry,
    unread: list[Exception],
) -> int:
    """One delete batch in the transaction of *session*, after a locked read of the gate. The
    error of a failed read goes to *unread*."""
    try:
        scope = await read_expiry_scope(session, user_id)
    except Exception as exc:  # noqa: BLE001 - an unread gate expires nothing
        logger.warn(f"[MemoryEnrichment] parked turns kept, gate unread: {type(exc).__name__}")
        unread.append(exc)
        await session.rollback()
        return 0
    if scope is None or not scope.expires(project):
        return 0
    return await parked_turns.delete_parked_turns(
        session,
        user_id=user_id,
        session_ids=session_ids,
        project=project,
        loose=loose,
        cutoff_iso=cutoff_iso,
        grace_cutoff_iso=expiry.grace_cutoff_iso,
        limit=expiry.limit,
        archive=expiry.archive,
    )


async def _expire_of_user(
    user_id: str,
    closed: dict[str | None, list[str]],
    expiry: _Expiry,
    drain: Drain,
) -> tuple[int, bool]:
    total = 0
    unread: list[Exception] = []
    for project, session_ids in closed.items():
        # A project is here only when a turn of it is older than the cutoff of its scope.
        cutoff_iso = cast(str, expiry.cutoff_of((user_id, project)))
        # The group with no project has no turn of its own project.
        steps = (True,) if project is None else (True, False)
        for chunk in batched(session_ids, parked_turns.SESSIONS_PER_STATEMENT):
            for loose in steps:
                deleted, drained = await drain(
                    partial(
                        _delete_batch,
                        user_id=user_id,
                        session_ids=chunk,
                        project=project,
                        loose=loose,
                        cutoff_iso=cutoff_iso,
                        expiry=expiry,
                        unread=unread,
                    )
                )
                total += deleted
                if not drained:
                    return total, False
                if unread:  # An unread gate ends the work of this user.
                    return total, True
    return total, True


async def expire_parked_turns(
    sm: async_sessionmaker[AsyncSession],
    *,
    drain: Drain,
    cutoff_of: CutoffOf,
    latest_cutoff_iso: str | None,
    grace_cutoff_iso: str | None,
    archive: bool,
    limit: int,
    deadline: float,
) -> tuple[int, bool]:
    """Expire the old turns of the parked sessions, and wake those of their jobs that are open
    now. Return the rows deleted and whether the work is drained.

    *latest_cutoff_iso* is the latest cutoff of any scope, or None when nothing can expire.
    *limit* is the rows of one batch. *deadline* is the end of the sweep budget. The first error
    of a failed read or delete is raised after the work of the other users.
    """
    if latest_cutoff_iso is None:
        return 0, True
    expiry = _Expiry(cutoff_of, grace_cutoff_iso, archive, limit)
    failures: list[Exception] = []
    old = await parked_turns.old_parked_turns(
        sm,
        cutoff_iso=latest_cutoff_iso,
        grace_cutoff_iso=grace_cutoff_iso,
        deadline=deadline,
        failures=failures,
    )
    total, drained = 0, True
    for user_id, jobs in _due(old, cutoff_of).items():
        try:
            closed = await _wake_open(sm, user_id, jobs)
        except Exception as exc:  # noqa: BLE001 - an unread gate expires nothing
            logger.warn(f"[MemoryEnrichment] parked turns kept, gate unread: {type(exc).__name__}")
            continue
        try:
            deleted, drained = await _expire_of_user(user_id, closed, expiry, drain)
        except Exception as exc:  # noqa: BLE001 - the other users go on
            kind = type(exc).__name__
            logger.warn(f"[MemoryEnrichment] parked turns kept, delete failed: {kind}")
            failures.append(exc)
            continue
        total += deleted
        if not drained:
            break
    if failures:
        raise failures[0]
    return total, drained
