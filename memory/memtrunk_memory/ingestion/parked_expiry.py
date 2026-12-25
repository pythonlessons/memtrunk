"""A turn that waits behind a closed Deep memory switch expires by the normal retention rule.

With consolidation on, a turn expires only when a digest covers it. No digest covers a turn while
the switch of its project is closed. So the retention sweep handles these parked turns here. The
normal expiry runs first and has at most half of the budget then (``enrichment.py``), so the parked
turns get a part of each sweep.

An installation can hold many parked sessions, and most sweeps expire none of them. So one read
first finds the parked sessions that hold an old enough turn. The sweep reads the gate only for
those, one time for each user. A second read gives the projects of the turns with no project. It
runs for one user, directly before the gate read of that user, so a sweep with many users deletes
soon.

The normal expiry can end its part of the budget with turns left. Such a turn can still place a
turn with no project. So the sweep then skips each session in which the normal expiry has a turn of
a project left to delete. It neither wakes the job nor deletes a turn of that session. So the same
turns go in the end as when the normal expiry is done first.

A job keeps the reason ``gate_off`` until its next claim, so a person can open the switch before
that. The sweep reads the gate again and wakes each of those jobs that can run a project now. A job
with no old turn waits for its next claim. Then each delete transaction reads the gate one more
time, under a lock of the mirror rows. A failed read of the gate or a failed delete ends the work
of that user in this sweep, and the other users go on. The error of a failed read of the turns or
delete goes to the caller. A failed read of a gate is only logged.

The budget of one sweep can end before each user had a turn. So the users wait in a line that the
process keeps (``sweep_line.py``). The sweep takes the users by the number of the sweep in which
they started to wait, then by their oldest due turn (``_UserTurns.oldest_ts``). So a new user joins
at the end. A user leaves the line when the sweep takes it, also when a read or a delete of it then
fails. The first sweep of a process that takes a user orders the line at random, so restarts do not
give the same users each sweep.

A user in a line of N users is taken within ceil(N / min(m, 5)) sweeps. This holds when each of
those sweeps takes at least m users from the line, m at least 1, and its first read finds the user.
The 5 is the number of failed placing reads in a row that ends these reads. With a restart before
each sweep there is no fixed bound, but each user has the same chance for each place.

The delete work of a user is a list of pairs: the turns with no project and then the turns of the
project, for one project and one chunk of sessions. A turn of a user always starts one pair, also
when slow reads used its time. Each of the two steps gets a batch, but a full batch of the first step
ends the turn when the time is over. After the pair, both time limits apply, its own of
``_USER_SECONDS`` and that of the sweep, also when the turn deleted no row. So past its time limit,
a sweep ends the reads of one user and runs one pair of that user at most. A turn deletes at most
``_USER_BATCHES`` full batches of rows. A user that is not done goes to the end of the list of this
sweep. The order of the pairs is random, so a user whose first pairs delete nothing reaches each
pair at some time.

A session can hold turns of several projects. One sweep expires the old turns of each closed one.
A turn with no project expires with the project that it belongs to
(``repositories/unread_turns.py``). One that belongs to none is closed, because no digest can read
it. The turns with no project of a project expire first, in their own transactions.

Turns expire only for a switch of the project, or for the default that a project starts with. A
memory switch of the whole user, of the org or an admin forbid never expires a turn. With auth on,
a user with no mirror row keeps each turn.
"""

from __future__ import annotations

import random
import time
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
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
from .sweep_line import Drain, Share, SweepLine

# What one user may delete and how long it may take, before the next user runs.
_USER_BATCHES: Final = 10
_USER_SECONDS: Final = 10.0
_line: SweepLine[str] = SweepLine()
_random = random.Random()


# A project, a chunk of its sessions, and the delete steps that are left for them. A step is True
# when it takes the turns with no project.
_Pair = tuple[str | None, Sequence[str], deque[bool]]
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
    # The oldest due turn of a project, and the oldest old turn with no project.
    due_ts: str | None = None
    loose_ts: str | None = None
    # The projects of each job with a turn that is due.
    jobs: dict[parked_turns.ParkedJob, set[str | None]] = field(default_factory=dict)
    # The jobs with old turns with no project, which no read placed yet.
    loose: list[parked_turns.ParkedJob] = field(default_factory=list)
    # None until the wake step, then the pairs that are left.
    pairs: deque[_Pair] | None = None
    logged: bool = False

    @property
    def oldest_ts(self) -> str:
        """A turn with no project can be not due. So it counts only when no other turn is due."""
        return cast(str, self.due_ts or self.loose_ts)

    def log_kept(self, what: str, exc: Exception) -> None:
        """One line for each user and sweep, with no text of the error."""
        if not self.logged:
            logger.warn(f"[MemoryEnrichment] parked turns kept, {what}: {type(exc).__name__}")
            self.logged = True


def reset_for_testing(*, restarted: bool = False) -> None:
    _line.reset(restarted=restarted)


def waiting() -> set[str]:
    """The users who wait for a turn."""
    return set(_line.waiting)


def _is_due(turns: parked_turns.OldTurns, cutoff_of: CutoffOf) -> bool:
    cutoff_iso = cutoff_of((turns.job.userId, turns.project))
    return cutoff_iso is not None and turns.oldest_ts < cutoff_iso


def _due(old: Sequence[parked_turns.OldTurns], cutoff_of: CutoffOf) -> list[_UserTurns]:
    """The users with a turn that is due or has no placed project."""
    users: dict[str, _UserTurns] = {}
    for turns in old:
        if not (turns.loose or _is_due(turns, cutoff_of)):
            continue
        user_id = turns.job.userId
        if (work := users.get(user_id)) is None:
            work = users[user_id] = _UserTurns(user_id)
        if turns.loose:
            work.loose.append(turns.job)
            work.loose_ts = min(turns.oldest_ts, work.loose_ts or turns.oldest_ts)
        else:
            work.jobs.setdefault(turns.job, set()).add(turns.project)
            work.due_ts = min(turns.oldest_ts, work.due_ts or turns.oldest_ts)
    return list(users.values())


def _in_order(users: list[_UserTurns], *, complete: bool) -> deque[_UserTurns]:
    """*users* in the order of the line. With *complete* the read left out no user."""
    work = {entry.user_id: entry for entry in users}
    ranks = {user_id: (entry.oldest_ts, user_id) for user_id, entry in work.items()}
    return deque(work[user_id] for user_id in _line.order(ranks, complete=complete))


async def _place(reads: parked_turns.LooseReads, work: _UserTurns, cutoff_of: CutoffOf) -> None:
    """Add to the jobs of *work* the projects whose turns with no project are due."""
    placed, error = await reads.of_user(work.user_id, work.loose)
    if error is not None:
        work.log_kept("read failed", error)
    for turns in placed:
        if _is_due(turns, cutoff_of):
            work.jobs.setdefault(turns.job, set()).add(turns.project)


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


async def _drop_unfinished(
    sm: async_sessionmaker[AsyncSession],
    work: _UserTurns,
    expiry: _Expiry,
    latest_cutoff_iso: str,
) -> None:
    """Take out of *work* the jobs whose session holds a turn of a project that the normal expiry
    has left to delete."""
    async with sm() as session:
        left = await parked_turns.left_to_the_normal_expiry(
            session,
            user_id=work.user_id,
            session_ids=[job.sessionId for job in work.jobs],
            cutoff_iso=latest_cutoff_iso,
            grace_cutoff_iso=expiry.grace_cutoff_iso,
        )
    unfinished = {
        session_id
        for session_id, project, oldest_ts in left
        if (cutoff := expiry.cutoff_of((work.user_id, project))) is not None and oldest_ts < cutoff
    }
    work.jobs = {job: old for job, old in work.jobs.items() if job.sessionId not in unfinished}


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


def _pairs(closed: Mapping[str | None, list[str]]) -> deque[_Pair]:
    # The group with no project has no turn of its own project.
    pairs = [
        (project, chunk, deque((True,) if project is None else (True, False)))
        for project, session_ids in closed.items()
        for chunk in batched(session_ids, parked_turns.SESSIONS_PER_STATEMENT)
    ]
    _random.shuffle(pairs)
    return deque(pairs)


async def _expire_of_user(
    work: _UserTurns, share: Share, expiry: _Expiry, drain: Drain, unread: list[Exception]
) -> tuple[int, bool]:
    """Run the pairs of one user while its share lasts, and one pair in each case. Return the rows
    deleted and whether the budget of the sweep lasts. ``work.pairs`` keeps the work that is left.
    The error of a failed read of the gate goes to *unread*."""
    pairs = cast(deque[_Pair], work.pairs)
    total, first = 0, True
    while pairs:
        project, chunk, steps = pairs[0]
        # A project is here only when a turn of it is older than the cutoff of its scope.
        cutoff_iso = cast(str, expiry.cutoff_of((work.user_id, project)))
        while steps:
            share.owed = first
            if not share.allows_batch(expiry.limit):
                return total, True
            batch = partial(
                _delete_batch,
                user_id=work.user_id,
                session_ids=chunk,
                project=project,
                loose=steps[0],
                cutoff_iso=cutoff_iso,
                expiry=expiry,
                unread=unread,
            )
            deleted, drained = await drain(batch, share)
            total += deleted
            if unread:  # An unread gate ends the work of this user.
                pairs.clear()
                return total, True
            if not drained:  # Else the share still allows a batch, and the budget ended it.
                return total, not share.allows_batch(expiry.limit)
            steps.popleft()
        pairs.popleft()
        first = False
    return total, True


async def expire_parked_turns(
    sm: async_sessionmaker[AsyncSession],
    *,
    drain: Drain,
    lasts: Callable[[], bool],
    cutoff_of: CutoffOf,
    latest_cutoff_iso: str | None,
    grace_cutoff_iso: str | None,
    archive: bool,
    limit: int,
    deadline: float,
    errors: list[Exception],
    normal_done: bool,
) -> tuple[int, bool]:
    """Expire the old turns of the parked sessions, and wake those of their jobs that are open
    now. Return the rows deleted and whether the work is drained.

    *latest_cutoff_iso* is the latest cutoff of any scope, or None when nothing can expire.
    *limit* is the rows of one batch. *lasts* says whether the budget of the sweep holds one more
    batch, and *deadline* is the end of its time. Each error of a failed read or delete goes to
    *errors* after the work of the other users. *normal_done* says that the normal expiry has no
    turn left to delete.
    """
    if latest_cutoff_iso is None:
        _line.waiting.clear()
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
    reads = parked_turns.LooseReads(sm, latest_cutoff_iso, grace_cutoff_iso, failures)
    queue = _in_order(_due(old, cutoff_of), complete=not failures)
    while queue:
        # Before the next user leaves the line, so it keeps its number when nothing is left.
        if not lasts():
            drained = False
            break
        work = queue.popleft()
        share = Share(_USER_BATCHES * limit, time.monotonic() + _USER_SECONDS)
        if work.pairs is None:
            # The reads had ended, so a user with turns that no read placed keeps its number.
            if not (work.loose and reads.ended):
                _line.take(work.user_id)
                await _place(reads, work, cutoff_of)
            if work.jobs and not normal_done:
                try:
                    await _drop_unfinished(sm, work, expiry, latest_cutoff_iso)
                except Exception as exc:  # noqa: BLE001 - an unread session expires nothing
                    work.log_kept("read failed", exc)
                    failures.append(exc)
                    continue
            try:
                closed = await _wake_open(sm, work.user_id, work.jobs) if work.jobs else {}
                work.pairs = _pairs(closed)
            except Exception as exc:  # noqa: BLE001 - an unread gate expires nothing
                work.log_kept("gate unread", exc)
                continue
        unread: list[Exception] = []
        try:
            deleted, drained = await _expire_of_user(work, share, expiry, drain, unread)
        except Exception as exc:  # noqa: BLE001 - the other users go on
            work.log_kept("delete failed", exc)
            failures.append(exc)
            continue
        total += deleted
        if unread:
            work.log_kept("gate unread", unread[0])
        if not drained:
            break
        if work.pairs:
            queue.append(work)
    errors.extend(failures)
    return total, drained
