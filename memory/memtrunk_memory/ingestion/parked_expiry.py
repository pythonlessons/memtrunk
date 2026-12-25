"""A turn that waits behind a closed Deep memory switch expires by the normal retention rule.

With consolidation on, a turn expires only when a digest covers it. No digest covers a turn while
the switch of its project is closed. So the retention sweep handles these parked turns here.

An installation can hold many parked sessions, and most sweeps expire none of them. So one read
first finds the parked sessions that hold an old enough turn. The sweep reads the gate only for
those, one time for each user. A second read gives the projects of the turns with no project. It runs
for one user, directly before the gate read of that user, so a sweep with many users deletes soon.

A job keeps the reason ``gate_off`` until its next claim, so a person can open the switch before
that. The sweep reads the gate again and wakes each of those jobs that can run a project now. A job
with no old turn waits for its next claim. Then each delete transaction reads the gate one more
time, under a lock of the mirror rows. A failed read of the gate or a failed delete ends the work
of that user in this sweep, and the other users go on. The sweep then raises the first error of a
failed read of the turns or delete. A failed read of a gate is only logged.

The budget of one sweep can end before each user had a turn. So the user with the oldest old turn
goes first. Before the next user runs, one user deletes at most ``_USER_BATCHES`` full batches of
rows, and starts no batch after ``_USER_SECONDS``. A user that is not done goes to the end of the
list. A user goes behind the others in the next sweep when a read or a delete of it failed. It also
goes behind when the sweep ended its work and its oldest old turn is still there. And it goes behind
when it used all of its time and the sweep ended before it was done.

A session can hold turns of several projects. One sweep expires the old turns of each closed one.
A turn with no project expires with the project that it belongs to
(``repositories/unread_turns.py``). One that belongs to none is closed, because no digest can read
it. The turns with no project of a project expire first, in their own transactions.

Turns expire only for a switch of the project, or for the default that a project starts with. A
memory switch of the whole user, of the org or an admin forbid never expires a turn. With auth on,
a user with no mirror row keeps each turn.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from itertools import batched
from typing import Final, cast

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import parked_turns
from ..repositories.unread_turns import unread_projects
from ..shared.platform.clock import now_iso
from ..shared.platform.logs import logger
from .consolidation_memory_gate import read_expiry_scope

DeleteBatch = Callable[[AsyncSession], Awaitable[int]]
# What one user may delete and how long it may take, before the next user runs.
_USER_BATCHES: Final = 10
_USER_SECONDS: Final = 10.0
# By user: the user goes behind the others while its oldest old turn is not newer than this time.
# Each sweep replaces it. A restart forgets it, which costs one sweep at most.
_behind: dict[str, str] = {}


@dataclass(slots=True)
class Share:
    """What one user may still spend before the next user runs: deleted rows and time."""

    rows: int
    deadline: float

    def allows_batch(self, limit: int) -> bool:
        """Whether the rows left hold a full batch of *limit* rows and the time has not passed."""
        return self.rows >= limit and time.monotonic() < self.deadline


# Runs a batch statement in committed transactions while the budget of the sweep and the share
# last. It returns the rows deleted and whether the work is drained.
Drain = Callable[[DeleteBatch, Share], Awaitable[tuple[int, bool]]]
# One delete step: a project, its sessions, and whether it takes the turns with no project.
_Step = tuple[str | None, Sequence[str], bool]
# The retention cutoff of one (userId, project) scope, or None when nothing expires there.
CutoffOf = Callable[[tuple[str, str | None]], str | None]


@dataclass(frozen=True, slots=True)
class _Expiry:
    cutoff_of: CutoffOf
    grace_cutoff_iso: str | None
    archive: bool
    limit: int


@dataclass(slots=True)
class _UserTurns:
    """The work of one user in a sweep."""

    user_id: str
    oldest_ts: str
    # The projects of each job with a turn that is due.
    jobs: dict[parked_turns.ParkedJob, set[str | None]] = field(default_factory=dict)
    # The jobs with old turns with no project, which no read placed yet.
    loose: list[parked_turns.ParkedJob] = field(default_factory=list)
    # None until the wake step, then the delete steps that are left.
    steps: deque[_Step] | None = None
    # No read placed the loose turns, because the reads of the sweep had ended.
    unplaced: bool = False
    # A share of this user ended at its time limit.
    slow: bool = False


def reset_for_testing() -> None:
    _behind.clear()


def _is_due(turns: parked_turns.OldTurns, cutoff_of: CutoffOf) -> bool:
    cutoff_iso = cutoff_of((turns.job.userId, turns.project))
    return cutoff_iso is not None and turns.oldest_ts < cutoff_iso


def _due(old: Sequence[parked_turns.OldTurns], cutoff_of: CutoffOf) -> list[_UserTurns]:
    """The users with a turn that is due or has no placed project, in the order of the sweep."""
    users: dict[str, _UserTurns] = {}
    for turns in old:
        if not (turns.loose or _is_due(turns, cutoff_of)):
            continue
        user_id = turns.job.userId
        if (work := users.get(user_id)) is None:
            work = users[user_id] = _UserTurns(user_id, turns.oldest_ts)
        work.oldest_ts = min(work.oldest_ts, turns.oldest_ts)
        if turns.loose:
            work.loose.append(turns.job)
        else:
            work.jobs.setdefault(turns.job, set()).add(turns.project)

    def rank(work: _UserTurns) -> tuple[bool, str, str]:
        behind = work.oldest_ts <= _behind.get(work.user_id, "")
        return behind, work.oldest_ts, work.user_id

    return sorted(users.values(), key=rank)


async def _place(reads: parked_turns.LooseReads, work: _UserTurns, cutoff_of: CutoffOf) -> bool:
    """Add to the jobs of *work* the projects whose turns with no project are due. Return True when
    the read failed."""
    placed, failed = await reads.of_user(work.user_id, work.loose)
    for turns in placed:
        if _is_due(turns, cutoff_of):
            work.jobs.setdefault(turns.job, set()).add(turns.project)
    return failed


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


def _steps(closed: Mapping[str | None, list[str]]) -> deque[_Step]:
    # The group with no project has no turn of its own project.
    return deque(
        (project, chunk, loose)
        for project, session_ids in closed.items()
        for chunk in batched(session_ids, parked_turns.SESSIONS_PER_STATEMENT)
        for loose in ((True,) if project is None else (True, False))
    )


async def _expire_of_user(
    work: _UserTurns, expiry: _Expiry, drain: Drain, unread: list[Exception]
) -> tuple[int, bool]:
    """Run the delete steps of one user while its share lasts. Return the rows deleted and whether
    the budget of the sweep lasts. ``work.steps`` keeps the work that is left. The error of a failed
    read of the gate goes to *unread*."""
    steps = cast(deque[_Step], work.steps)
    share = Share(_USER_BATCHES * expiry.limit, time.monotonic() + _USER_SECONDS)
    total, lasts = 0, True
    while steps and share.allows_batch(expiry.limit):
        project, chunk, loose = steps[0]
        # A project is here only when a turn of it is older than the cutoff of its scope.
        cutoff_iso = cast(str, expiry.cutoff_of((work.user_id, project)))
        batch = partial(
            _delete_batch,
            user_id=work.user_id,
            session_ids=chunk,
            project=project,
            loose=loose,
            cutoff_iso=cutoff_iso,
            expiry=expiry,
            unread=unread,
        )
        deleted, drained = await drain(batch, share)
        total += deleted
        if unread:  # An unread gate ends the work of this user.
            steps.clear()
        elif drained:
            steps.popleft()
        elif share.allows_batch(expiry.limit):
            lasts = False
            break
    work.slow = work.slow or time.monotonic() >= share.deadline
    return total, lasts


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
    behind: dict[str, str] = {}
    reads = parked_turns.LooseReads(sm, latest_cutoff_iso, grace_cutoff_iso, failures)
    queue = deque(_due(old, cutoff_of))
    while queue:
        if time.monotonic() >= deadline:
            drained = False
            break
        work = queue.popleft()
        if work.steps is None:
            work.unplaced = bool(work.loose) and reads.ended
            if not work.unplaced and await _place(reads, work, cutoff_of):
                behind[work.user_id] = latest_cutoff_iso
            try:
                closed = await _wake_open(sm, work.user_id, work.jobs) if work.jobs else {}
                work.steps = _steps(closed)
            except Exception as exc:  # noqa: BLE001 - an unread gate expires nothing
                kind = type(exc).__name__
                logger.warn(f"[MemoryEnrichment] parked turns kept, gate unread: {kind}")
                behind[work.user_id] = latest_cutoff_iso
                continue
        unread: list[Exception] = []
        try:
            deleted, drained = await _expire_of_user(work, expiry, drain, unread)
        except Exception as exc:  # noqa: BLE001 - the other users go on
            kind = type(exc).__name__
            logger.warn(f"[MemoryEnrichment] parked turns kept, delete failed: {kind}")
            failures.append(exc)
            behind[work.user_id] = latest_cutoff_iso
            continue
        total += deleted
        if unread:
            behind[work.user_id] = latest_cutoff_iso
        if work.steps:
            queue.append(work)
        elif not work.unplaced:  # Else the next sweep places its turns first.
            behind.setdefault(work.user_id, work.oldest_ts)
        if not drained:  # The user is back in the list, for the marks below.
            break
    # The sweep ended before a user that used all of its time was done.
    behind.update({work.user_id: latest_cutoff_iso for work in queue if work.slow})
    _behind.clear()
    _behind.update(behind)
    if failures:
        raise failures[0]
    return total, drained
