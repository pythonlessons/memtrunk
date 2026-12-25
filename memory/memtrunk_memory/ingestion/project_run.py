"""The project of a digest run, and the turns that the run reads.

One run reads the turns of one project only. So each consent check of the run asks about the
project of every turn in it. The run belongs to a project whose Deep memory switch is open: the one
with the oldest unread turn among those that are due, else the one with the oldest unread turn. A
turn with no project belongs to the project of the nearest earlier turn of its session
(``repositories/unread_turns.py``), and it goes with the runs of that project.

The job counts the failed digests of the session and names the project of the last one. While that
count is above 0, the next open project that is due behind the named one goes first. A success of
another project keeps the count and the name, so a project whose digest always fails still ends in
the dead state. When such a run takes all the turns of its project that are left, the named project
goes next, also when new turns arrive for the other one. A free retry after a paid call goes to the
named project too. Else a success of another project would reset the streak of these retries, and
the paid call would repeat without an end.

A session can hold unread turns that the run does not take. Such a session then runs only when the
turns of the run are due by the normal triggers: they are idle, or they fill a window. Else each new
turn of an open project would give one more small digest.
"""

from __future__ import annotations

from itertools import batched
from typing import Any, Literal, NamedTuple

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories.consolidation_jobs import PAID_DEFER_REASONS
from ..repositories.unread_turns import (
    IDS_PER_STATEMENT,
    ProjectTurns,
    placed_ids,
    unread_projects,
)
from ..shared.models import SessionMemory
from .consolidation_memory_gate import DeepGateCache, deep_memory_enabled_for
from .digest_batch import plan_run, run_row_limit
from .digest_input import _digestible


class RunTriggers(NamedTuple):
    """When turns are due: older than *idle_cutoff_iso*, or a full window of *min_turns* turns or
    *min_chars* characters. A *min_chars* of 0 turns the window off."""

    idle_cutoff_iso: str
    min_turns: int
    min_chars: int


class Run(NamedTuple):
    project: str
    turns: list[dict[str, Any]]
    # True when the bound of a run left turns of this project for a later run.
    bounded: bool
    # True when unread turns of the session stay outside this run, so the job goes back.
    remainder: bool
    # None when a success resets the failures of the job. Else they belong to another project and
    # stay, and True means that the other project goes next.
    failed_next: bool | None


class Wait(NamedTuple):
    """No run now. ``gate_off`` parks the job behind the closed switch of *project*. ``cancelled``
    only defers it, because no switch is closed."""

    project: str | None
    reason: Literal["gate_off", "cancelled"]


def _due(run: ProjectTurns, triggers: RunTriggers) -> bool:
    """Whether the turns of the run are due."""
    if run.newest_ts < triggers.idle_cutoff_iso:
        return True
    return bool(triggers.min_chars) and (
        run.turns >= triggers.min_turns or run.chars >= triggers.min_chars
    )


def _pick(
    opened: list[ProjectTurns], failing: str | None, job: dict[str, Any], triggers: RunTriggers
) -> ProjectTurns | None:
    """The open project of the run: the first due one, else the first one. With a due *failing*
    project, the due one behind it goes first, unless *failing* is next."""
    if not (due := [group for group in opened if _due(group, triggers)]):
        return opened[0] if opened else None
    at = next((index for index, group in enumerate(due) if group.project == failing), None)
    if at is None:
        return due[0]
    # Only a success of another project leaves a streak with no reason.
    reason = job["lastDeferReason"]
    failing_next = reason in PAID_DEFER_REASONS or (reason is None and job["deferrals"] > 0)
    return due[at if failing_next else (at + 1) % len(due)]


async def _load_turns(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    session_id: str,
    project: str,
    limit: int | None,
) -> list[dict[str, Any]]:
    """At most *limit* unread turns of the session that belong to *project*, oldest first."""
    from ..repositories.session_memory import get_working_turns  # noqa: PLC0415

    async with sm() as session:
        ids = await placed_ids(
            session, user_id=user_id, session_id=session_id, project=project, limit=limit
        )
    turns: list[dict[str, Any]] = []
    for chunk in batched(ids, IDS_PER_STATEMENT):
        only = SessionMemory.id.in_(chunk)
        turns += await get_working_turns(sm, user_id=user_id, session_id=session_id, only=only)
    return turns


async def plan_job_run(
    sm: async_sessionmaker[AsyncSession],
    job: dict[str, Any],
    *,
    max_chunks: int,
    gate_cache: DeepGateCache,
    triggers: RunTriggers,
) -> Run | Wait | None:
    """The run of *job*, why it must wait, or None when the session holds no unread turn."""
    user_id, session_id = job["userId"], job["sessionId"]
    async with sm() as session:
        found = await unread_projects(session, user_id=user_id, session_ids=[session_id])
    if not (groups := found.get(session_id)):
        return None
    opened = [
        group
        for group in groups
        if group.project is not None
        and await deep_memory_enabled_for(sm, user_id, group.project, gate_cache)
    ]
    failing = job["project"] if job["attempts"] else None
    # A due project goes before one that is not, so a live one does not hold an idle one back.
    own = _pick(opened, failing, job, triggers)
    if own is None or (project := own.project) is None:
        return Wait(groups[0].project, "gate_off")
    outside = [group for group in groups if group is not own]
    if outside and not _due(own, triggers):
        closed = [group for group in outside if group not in opened]
        return Wait(closed[0].project, "gate_off") if closed else Wait(project, "cancelled")
    # The window that moves ahead belongs to the failing project.
    failures = job["attempts"] if job["project"] in (None, project) else 0
    limit = run_row_limit(max_chunks, failures)
    while True:
        loaded = await _load_turns(
            sm, user_id=user_id, session_id=session_id, project=project, limit=limit
        )
        if not loaded:
            return None
        planned = plan_run(
            loaded,
            max_chunks=max_chunks,
            failures=failures,
            digestible=_digestible,
            limit=limit,
        )
        if planned is not None:
            break
        limit = (limit or len(loaded)) * 2
    kept = failing != project and any(group.project == failing for group in outside)
    return Run(
        project,
        planned.turns,
        planned.remainder,
        planned.remainder or bool(outside),
        not planned.remainder if kept and failing is not None else None,
    )
