"""The turns of a session that no digest has read yet, and the project that each belongs to.

A turn belongs to its own project. A turn with no project is unattributed, and no Deep memory
switch names it. It belongs to the project of the nearest earlier turn of its session that has one.
So a turn that follows the text of one project never goes into the digest of another. A turn with no
project and no earlier turn with a project belongs to none, so no digest reads it.

A digest run takes the turns of one project (``ingestion/project_run.py``), and the retention
sweep expires the turns of one project (``ingestion/parked_expiry.py``). Nothing here returns the
text of a turn.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from typing import Final

from sqlalchemy import ColumnElement, and_, case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from ..shared.models import SessionMemory

SESSIONS_PER_STATEMENT: Final = 500
# The rows that place a later turn: the turns, and the digests that stay after turns expire.
_PLACING_ROLES: Final = ("user", "assistant", "summary")


@dataclass(frozen=True, slots=True)
class ProjectTurns:
    """The unread turns of one project in one session."""

    project: str | None
    oldest_ts: str
    newest_ts: str
    turns: int
    chars: int


def turn_project(row: type[SessionMemory] = SessionMemory) -> ColumnElement[str | None]:
    """The project that the *row* of the enclosing statement belongs to."""
    prior = aliased(SessionMemory)
    earlier = (
        select(prior.project)
        .where(
            prior.userId == row.userId,
            prior.sessionId == row.sessionId,
            prior.project.is_not(None),
            prior.role.in_(_PLACING_ROLES),
            or_(prior.ts < row.ts, and_(prior.ts == row.ts, prior.id < row.id)),
        )
        # At one time, a turn places before a digest.
        .order_by(prior.ts.desc(), case((prior.role == "summary", 1), else_=0), prior.id.desc())
        .limit(1)
        .correlate(row)
        .scalar_subquery()
    )
    return func.coalesce(row.project, earlier)


def unread_turns(user_id: str, session_ids: Sequence[str]) -> ColumnElement[bool]:
    return and_(
        SessionMemory.userId == user_id,
        SessionMemory.sessionId.in_(session_ids),
        SessionMemory.tier == "working",
        SessionMemory.consolidatedAt.is_(None),
    )


async def unread_projects(
    session: AsyncSession, *, user_id: str, session_ids: Sequence[str]
) -> dict[str, list[ProjectTurns]]:
    """The unread turns of each session by project, the project with the oldest turn first. A
    session with no unread turn is absent."""
    projects: dict[str, list[ProjectTurns]] = defaultdict(list)
    for chunk in batched(session_ids, SESSIONS_PER_STATEMENT):
        turns = (
            select(
                SessionMemory.sessionId.label("session_id"),
                turn_project().label("project"),
                SessionMemory.ts,
                SessionMemory.id,
                func.length(SessionMemory.content).label("chars"),
            )
            .where(unread_turns(user_id, chunk))
            .subquery()
        )
        oldest = func.min(turns.c.ts)
        stmt = (
            select(
                turns.c.session_id,
                turns.c.project,
                oldest,
                func.max(turns.c.ts),
                func.count(),
                func.coalesce(func.sum(turns.c.chars), 0),
            )
            .group_by(turns.c.session_id, turns.c.project)
            .order_by(turns.c.session_id, oldest, func.min(turns.c.id))
        )
        for session_id, *group in await session.execute(stmt):
            projects[session_id].append(ProjectTurns(*group))
    return dict(projects)
