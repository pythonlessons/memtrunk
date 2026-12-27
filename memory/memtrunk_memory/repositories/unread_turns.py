"""The turns of a session that no digest has read yet, and the project that each belongs to.

A turn belongs to its own project. A turn with no project is unattributed, and no Deep memory
switch names it. It belongs to its stored place (``stored_places``), and with none to the project
of the nearest earlier turn or digest of its session that has one. So a turn that follows the text
of one project does not go into the digest of another. A turn with a stored place also places the
later turns. A digest run also places by the archive rows and by the captured turns with no memory
row (``turn_history``), and it reads none of them. A turn of a subagent places no other turn,
because it can run in another project than the session. A turn with no project, no stored place and
no such earlier turn belongs to none, so no digest reads it.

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
from .turn_history import turn_history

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
    the nearest earlier turn with a project, the nearest earlier digest and the nearest earlier
    turn with a stored place, and the newest of the three places it. At one time they rank in that
    order. So the rows that can place have one order, and the delete of a row changes only the
    turns that it placed.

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
    digest = and_(places, row.role == "summary")
    turn = and_(places, row.role != "summary", row.project.is_not(None))
    # A turn that places by its stored place only.
    held = and_(places, row.role != "summary", row.project.is_(None))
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
            case((held, row.ts)).label("held_ts"),
            case((held, place)).label("held_project"),
            case((held, row.id)).label("held_id"),
            case((digest, row.ts)).label("digest_ts"),
            case((digest, place)).label("digest_project"),
            case((digest, row.id)).label("digest_id"),
            func.count(case((turn, 1)))
            .over(partition_by=row.sessionId, order_by=order)
            .label("turns_before"),
            func.count(case((digest, 1)))
            .over(partition_by=row.sessionId, order_by=order)
            .label("digests_before"),
            func.count(case((held, 1)))
            .over(partition_by=row.sessionId, order_by=order)
            .label("helds_before"),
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
    since_held = (counted.c.session_id, counted.c.helds_before)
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
                (since_turn, ("turn_ts", "turn_project", "turn_id")),
                (since_digest, ("digest_ts", "digest_project", "digest_id")),
                (since_held, ("held_ts", "held_project", "held_id")),
            )
            for name in names
        ),
    ).subquery()
    turn_is_nearer = and_(
        near.c.turn_ts.is_not(None),
        or_(near.c.digest_ts.is_(None), near.c.turn_ts >= near.c.digest_ts),
        or_(near.c.held_ts.is_(None), near.c.turn_ts >= near.c.held_ts),
    )
    digest_is_nearer = and_(
        near.c.digest_ts.is_not(None),
        or_(near.c.held_ts.is_(None), near.c.digest_ts >= near.c.held_ts),
    )

    def nearest(of: str) -> ColumnElement[Any]:
        return case(
            (turn_is_nearer, near.c[f"turn_{of}"]),
            (digest_is_nearer, near.c[f"digest_{of}"]),
            else_=near.c[f"held_{of}"],
        )

    return (
        select(
            near.c.id,
            near.c.session_id,
            near.c.project,
            near.c.stored,
            near.c.ts,
            near.c.chars,
            func.coalesce(near.c.project, near.c.stored, nearest("project")).label("placed"),
            nearest("id").label("anchor"),
        )
        .where(near.c.unread)
        .subquery()
    )


async def digest_turns(session: AsyncSession, user_id: str, session_ids: Sequence[str]) -> Subquery:
    """``placed_turns`` as a digest run reads it, with the history of ``turn_history``. Only an
    unread turn with no project and no stored place needs an earlier row. So the history is read
    only when a session has one. Such a turn can also arrive after that check. The read without the
    history leaves it out, because the stored rows alone can place it in a wrong project."""
    unplaced = and_(
        unread_turns(user_id, session_ids),
        SessionMemory.project.is_(None),
        SessionMemory.placedProject.is_(None),
    )
    if not await session.scalar(select(exists().where(unplaced))):
        turns = placed_turns(user_id, session_ids)
        own = or_(turns.c.project.is_not(None), turns.c.stored.is_not(None))
        return select(turns).where(own).subquery()
    history = turn_history(user_id, session_ids, waiting=False)
    return placed_turns(user_id, session_ids, history=history.c)


async def placed_ids(
    session: AsyncSession, *, user_id: str, session_id: str, project: str, limit: int | None
) -> list[int]:
    """The ids of the unread turns of the session that belong to *project*, oldest first."""
    turns = await digest_turns(session, user_id, [session_id])
    stmt = select(turns.c.id).where(turns.c.placed == project)
    return list(await session.scalars(stmt.order_by(turns.c.ts, turns.c.id).limit(limit)))


async def loose_places(
    session: AsyncSession, *, user_id: str, session_ids: Sequence[str], stored_only: bool = False
) -> list[tuple[int, str, str | None]]:
    """(id, session, project that it belongs to) of each unread turn with no project. A read finds
    first if there is one, so sessions with none run no pass. With *stored_only* only the rows of
    ``session_memory`` place, as the claim of an erase needs."""
    places: list[tuple[int, str, str | None]] = []
    for chunk in batched(session_ids, SESSIONS_PER_PASS):
        loose = and_(unread_turns(user_id, chunk), SessionMemory.project.is_(None))
        if not await session.scalar(select(exists().where(loose))):
            continue
        if stored_only:
            turns = placed_turns(user_id, chunk)
        else:
            turns = await digest_turns(session, user_id, chunk)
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
        turns = await digest_turns(session, user_id, chunk)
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
