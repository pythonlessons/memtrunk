"""The project of a digest run, and the turns that the run reads.

One run reads the turns of one project only. So each consent check of the run asks about the
project of every turn in it. The run belongs to the project with the oldest unread turn whose Deep
memory switch is open. A turn with no project belongs to the project of the nearest earlier turn of
its session (``repositories/unread_turns.py``), and it goes with the runs of that project.

A session can hold unread turns that the run does not take. Such a session then runs only when the
turns of the run are due by the normal triggers: they are idle, or they fill a window. Else each new
turn of an open project would give one more small digest.
"""

from __future__ import annotations

from typing import Any, Literal, NamedTuple

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories.unread_turns import ProjectTurns, turn_project, unread_projects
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


async def plan_job_run(
    sm: async_sessionmaker[AsyncSession],
    job: dict[str, Any],
    *,
    max_chunks: int,
    gate_cache: DeepGateCache,
    triggers: RunTriggers,
) -> Run | Wait | None:
    """The run of *job*, why it must wait, or None when the session holds no unread turn."""
    from ..repositories.session_memory import get_working_turns  # noqa: PLC0415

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
    if not opened or (project := opened[0].project) is None:
        return Wait(groups[0].project, "gate_off")
    outside = [group for group in groups if group is not opened[0]]
    if outside and not _due(opened[0], triggers):
        closed = [group for group in outside if group not in opened]
        return Wait(closed[0].project, "gate_off") if closed else Wait(project, "cancelled")
    limit = run_row_limit(max_chunks, job["attempts"])
    while True:
        loaded = await get_working_turns(
            sm,
            user_id=user_id,
            session_id=session_id,
            limit=limit,
            only=turn_project() == project,
        )
        if not loaded:
            return None
        planned = plan_run(
            loaded,
            max_chunks=max_chunks,
            failures=job["attempts"],
            digestible=_digestible,
            limit=limit,
        )
        if planned is not None:
            break
        limit = (limit or len(loaded)) * 2
    return Run(project, planned.turns, planned.remainder, planned.remainder or bool(outside))
