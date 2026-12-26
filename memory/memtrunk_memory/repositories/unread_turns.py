"""The turns of a session that no digest has read yet, and the project that each belongs to.

A turn belongs to its own project. A turn with no project is unattributed, and no Deep memory
switch names it. It belongs to its stored place (``stored_places``), and with none to the project
of the nearest earlier turn or digest of its session that has one. So a turn that follows the text
of one project does not go into the digest of another. A turn with a stored place also places the
later turns. A turn of a subagent places no other turn, because it can run in another project than
the session. A turn with no project, no stored place and no such earlier turn belongs to none, so no
digest reads it.

A digest run takes the turns of one project (``ingestion/project_run.py``), and the retention
sweep expires the turns of one project (``ingestion/parked_expiry.py``). Nothing here returns the
text of a turn.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from typing import Any, Final

from sqlalchemy import ColumnElement, Subquery, and_, case, exists, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from ..shared.models import MEMORY_NON_PROMOTABLE_SESSION_KINDS, SessionMemory

SESSIONS_PER_STATEMENT: Final = 500
IDS_PER_STATEMENT: Final = 10_000
# A placing pass reads each turn of its sessions. So one statement takes fewer sessions.
SESSIONS_PER_PASS: Final = 100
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


def unread_turns(user_id: str, session_ids: Sequence[str]) -> ColumnElement[bool]:
    return and_(
        SessionMemory.userId == user_id,
        SessionMemory.sessionId.in_(session_ids),
        SessionMemory.tier == "working",
        SessionMemory.consolidatedAt.is_(None),
    )


def placed_turns(user_id: str, session_ids: Sequence[str], *, history: Any = None) -> Subquery:
    """The unread turns of the sessions, each with ``placed``: the project that it belongs to.
    ``anchor`` is the id of the earlier turn or digest that places a turn with no project.

    ``placed`` comes from one pass over each session, never from a search for each turn. A count
    of the turns that have a project, in the order of the session, gives each such turn and the
    turns behind it one number. The digests have their own count. So a turn with no project finds
    the nearest earlier turn and the nearest earlier digest, and the newer of the two places it.
    At one time, a turn with a project places before a digest, and a digest before a turn with a
    stored place only.

    Do not join this subquery to the table, also not with ``IN``. With old statistics PostgreSQL
    then runs the pass one time for each turn.

    *history* replaces the table with other columns of the same names. Its ``inbox`` and ``seq``
    columns order the rows of one time.
    """
    row: Any = aliased(SessionMemory) if history is None else history
    order = (row.ts, row.id) if history is None else (row.ts, row.inbox, row.seq)
    unread = and_(row.tier == "working", row.consolidatedAt.is_(None))
    subagent = func.coalesce(row.sessionKind, "").in_(MEMORY_NON_PROMOTABLE_SESSION_KINDS)
    place = func.coalesce(row.project, row.placedProject)
    places = and_(place.is_not(None), row.role.in_(_PLACING_ROLES), ~subagent)
    turn = and_(places, row.role != "summary")
    digest = and_(places, row.role == "summary")
    counted = (
        select(
            row.id,
            row.sessionId.label("session_id"),
            row.project,
            row.placedProject.label("stored"),
            row.ts,
            unread.label("unread"),
            case((unread, func.length(row.content)), else_=0).label("chars"),
            case((turn, row.ts)).label("turn_ts"),
            case((turn, place)).label("turn_project"),
            case((turn, row.id)).label("turn_id"),
            case((and_(turn, row.project.is_(None)), 1)).label("turn_stored"),
            case((digest, row.ts)).label("digest_ts"),
            case((digest, place)).label("digest_project"),
            case((digest, row.id)).label("digest_id"),
            func.count(case((turn, 1)))
            .over(partition_by=row.sessionId, order_by=order)
            .label("turns_before"),
            func.count(case((digest, 1)))
            .over(partition_by=row.sessionId, order_by=order)
            .label("digests_before"),
        )
        .where(
            row.userId == user_id,
            row.sessionId.in_(session_ids),
            or_(unread, row.role.in_(_PLACING_ROLES)),
        )
        .subquery()
    )
    since_turn = (counted.c.session_id, counted.c.turns_before)
    since_digest = (counted.c.session_id, counted.c.digests_before)
    near = select(
        counted.c.id,
        counted.c.session_id,
        counted.c.project,
        counted.c.stored,
        counted.c.ts,
        counted.c.unread,
        counted.c.chars,
        *(
            func.max(counted.c[name]).over(partition_by=since).label(name)
            for since, names in (
                (since_turn, ("turn_ts", "turn_project", "turn_id", "turn_stored")),
                (since_digest, ("digest_ts", "digest_project", "digest_id")),
            )
            for name in names
        ),
    ).subquery()
    turn_is_nearer = or_(
        near.c.digest_ts.is_(None),
        near.c.turn_ts > near.c.digest_ts,
        and_(near.c.turn_ts == near.c.digest_ts, near.c.turn_stored.is_(None)),
    )
    earlier = case((turn_is_nearer, near.c.turn_project), else_=near.c.digest_project)
    return (
        select(
            near.c.id,
            near.c.session_id,
            near.c.project,
            near.c.stored,
            near.c.ts,
            near.c.chars,
            func.coalesce(near.c.project, near.c.stored, earlier).label("placed"),
            case((turn_is_nearer, near.c.turn_id), else_=near.c.digest_id).label("anchor"),
        )
        .where(near.c.unread)
        .subquery()
    )


async def placed_ids(
    session: AsyncSession, *, user_id: str, session_id: str, project: str, limit: int | None
) -> list[int]:
    """The ids of the unread turns of the session that belong to *project*, oldest first."""
    turns = placed_turns(user_id, [session_id])
    stmt = select(turns.c.id).where(turns.c.placed == project)
    return list(await session.scalars(stmt.order_by(turns.c.ts, turns.c.id).limit(limit)))


async def loose_places(
    session: AsyncSession, *, user_id: str, session_ids: Sequence[str]
) -> list[tuple[int, str, str | None]]:
    """(id, session, project that it belongs to) of each unread turn with no project. A read finds
    first if there is one, so sessions with none run no pass."""
    places: list[tuple[int, str, str | None]] = []
    for chunk in batched(session_ids, SESSIONS_PER_PASS):
        loose = and_(unread_turns(user_id, chunk), SessionMemory.project.is_(None))
        if not await session.scalar(select(exists().where(loose))):
            continue
        turns = placed_turns(user_id, chunk)
        stmt = select(turns.c.id, turns.c.session_id, turns.c.placed)
        rows = await session.execute(stmt.where(turns.c.project.is_(None)))
        places += [(row[0], row[1], row[2]) for row in rows]
    return places


async def unread_projects(
    session: AsyncSession, *, user_id: str, session_ids: Sequence[str]
) -> dict[str, list[ProjectTurns]]:
    """The unread turns of each session by project, the project with the oldest turn first. A
    session with no unread turn is absent."""
    projects: dict[str, list[ProjectTurns]] = defaultdict(list)
    for chunk in batched(session_ids, SESSIONS_PER_PASS):
        turns = placed_turns(user_id, chunk)
        oldest = func.min(turns.c.ts)
        stmt = (
            select(
                turns.c.session_id,
                turns.c.placed,
                oldest,
                func.max(turns.c.ts),
                func.count(),
                func.coalesce(func.sum(turns.c.chars), 0),
            )
            .group_by(turns.c.session_id, turns.c.placed)
            .order_by(turns.c.session_id, oldest, func.min(turns.c.id))
        )
        for session_id, *group in await session.execute(stmt):
            projects[session_id].append(ProjectTurns(*group))
    return dict(projects)
