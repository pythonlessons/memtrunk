"""The waiting turns with no project that an erase of a project takes with it.

Such a turn belongs to the project of an earlier turn (``unread_turns``). An erase of that project
deletes the earlier turn, and the turn then passes to a project before it. So the erase first
writes the project on it, and each delete finds it by the project.

The rule runs two times. One pass reads the stored rows, as a digest does. One pass also reads the
captured turns that have no memory row, because enrichment can store them later. A turn that
either pass puts in the project belongs to it. Nothing here returns the text of a turn.
"""

from __future__ import annotations

import time
from collections.abc import Collection, Sequence
from itertools import batched
from typing import Any

from sqlalchemy import Subquery, case, literal, null, select, union, union_all, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryCaptureTurn, SessionMemory, SessionMemoryChunk
from .enrichment_backlog import _ARCHIVED_TURN
from .unread_turns import (
    IDS_PER_STATEMENT,
    SESSIONS_PER_PASS,
    SESSIONS_PER_STATEMENT,
    loose_places,
    placed_turns,
)

# (memory id or captured turn id, session, project that it belongs to)
Place = tuple[int, str, str]

_NO_ROW = ~(
    select(SessionMemory.id).where(SessionMemory.sessionContentId == MemoryCaptureTurn.id).exists()
)


def _history(user_id: str, session_ids: Sequence[str]) -> Subquery:
    """The stored rows of the sessions and their captured turns with no memory row. A captured
    turn has a negative id. At one time it comes after each stored row, because its own row gets
    a higher id. A captured turn whose row is in the archive places others, and it is not waiting.
    """
    stored = select(
        SessionMemory.id,
        SessionMemory.id.label("seq"),
        literal(0).label("inbox"),
        SessionMemory.userId,
        SessionMemory.sessionId,
        SessionMemory.ts,
        SessionMemory.project,
        SessionMemory.role,
        SessionMemory.sessionKind,
        SessionMemory.tier,
        SessionMemory.consolidatedAt,
        literal("").label("content"),
    ).where(SessionMemory.userId == user_id, SessionMemory.sessionId.in_(session_ids))
    captured = select(
        (-MemoryCaptureTurn.id).label("id"),
        MemoryCaptureTurn.id.label("seq"),
        literal(1).label("inbox"),
        MemoryCaptureTurn.userId,
        MemoryCaptureTurn.sessionId,
        MemoryCaptureTurn.ts,
        MemoryCaptureTurn.project,
        MemoryCaptureTurn.role,
        MemoryCaptureTurn.sessionKind,
        case((_ARCHIVED_TURN, "archived"), else_="working").label("tier"),
        null().label("consolidatedAt"),
        literal("").label("content"),
    ).where(
        MemoryCaptureTurn.userId == user_id, MemoryCaptureTurn.sessionId.in_(session_ids), _NO_ROW
    )
    return union_all(stored, captured).subquery()


async def _sessions(
    session: AsyncSession, user_id: str, project: str | None, *, inbox: bool
) -> list[str]:
    """The sessions that hold a waiting turn with no project and a row of *project*, or of any
    project. With *inbox* a captured turn with no memory row counts as waiting too."""
    waiting: Any = (
        select(SessionMemory.sessionId)
        .distinct()
        .where(
            SessionMemory.userId == user_id,
            SessionMemory.tier == "working",
            SessionMemory.consolidatedAt.is_(None),
            SessionMemory.project.is_(None),
            SessionMemory.sessionId.is_not(None),
        )
    )
    if inbox:
        waiting = union(
            waiting,
            select(MemoryCaptureTurn.sessionId).where(
                MemoryCaptureTurn.userId == user_id,
                MemoryCaptureTurn.project.is_(None),
                MemoryCaptureTurn.sessionId.is_not(None),
                _NO_ROW,
                ~_ARCHIVED_TURN,
            ),
        )
    found: set[str] = set()
    for chunk in batched(set(await session.scalars(waiting)), SESSIONS_PER_STATEMENT):
        holds = [
            select(model.sessionId).where(
                model.userId == user_id,
                model.sessionId.in_(chunk),
                model.project.is_not(None) if project is None else model.project == project,
            )
            for model in (SessionMemory, MemoryCaptureTurn)
        ]
        found.update(await session.scalars(union(*holds)))
    return sorted(found)


async def _places(
    session: AsyncSession, user_id: str, session_ids: Sequence[str], deadline: float | None = None
) -> tuple[set[Place], set[Place]]:
    """The waiting turns with no project of the sessions, as (memory rows, captured turns). After
    *deadline*, a time of ``time.monotonic``, it raises ``TimeoutError`` before the next pass."""
    stored: set[Place] = set()
    captured: set[Place] = set()
    for chunk in batched(session_ids, SESSIONS_PER_PASS):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError
        by_rows = await loose_places(session, user_id=user_id, session_ids=chunk)
        stored.update((row_id, sid, owner) for row_id, sid, owner in by_rows if owner is not None)
        turns = placed_turns(user_id, chunk, history=_history(user_id, chunk).c)
        statement = select(turns.c.id, turns.c.session_id, turns.c.placed).where(
            turns.c.project.is_(None), turns.c.placed.is_not(None)
        )
        for turn_id, sid, owner in await session.execute(statement):
            (stored if turn_id > 0 else captured).add((abs(turn_id), sid, owner))
    return stored, captured


async def claim_loose_turns(
    session: AsyncSession,
    *,
    user_id: str,
    project: str | None,
    session_ids: Collection[str] | None = None,
) -> None:
    """Write *project* on the waiting turns with no project that belong to it, in the sessions of
    *session_ids* or in all of them. The group with no project claims nothing. The caller holds
    the erase lock and commits."""
    if project is None:
        return
    sessions = await _sessions(session, user_id, project, inbox=True)
    if session_ids is not None:
        sessions = [sid for sid in sessions if sid in session_ids]
    stored, captured = await _places(session, user_id, sessions)
    row_ids = sorted(row_id for row_id, _, owner in stored if owner == project)
    for chunk in batched(row_ids, IDS_PER_STATEMENT):
        own = (SessionMemory.userId == user_id, SessionMemory.id.in_(chunk))
        await session.execute(update(SessionMemory).where(*own).values(project=project))
        await session.execute(
            update(SessionMemoryChunk)
            .where(SessionMemoryChunk.userId == user_id, SessionMemoryChunk.memoryId.in_(chunk))
            .values(project=project)
        )
        await session.execute(
            update(MemoryCaptureTurn)
            .where(
                MemoryCaptureTurn.userId == user_id,
                MemoryCaptureTurn.id.in_(select(SessionMemory.sessionContentId).where(*own)),
            )
            .values(project=project)
        )
    turn_ids = sorted(turn_id for turn_id, _, owner in captured if owner == project)
    for chunk in batched(turn_ids, IDS_PER_STATEMENT):
        await session.execute(
            update(MemoryCaptureTurn)
            .where(MemoryCaptureTurn.userId == user_id, MemoryCaptureTurn.id.in_(chunk))
            .values(project=project)
        )


async def loose_rows(
    session: AsyncSession,
    *,
    user_id: str,
    project: str | None = None,
    deadline: float | None = None,
) -> set[Place]:
    """The waiting memory rows with no project that an erase of *project* takes. Without
    *project*, those of each project. A user with no waiting row runs one statement."""
    sessions = await _sessions(session, user_id, project, inbox=False)
    stored, _ = await _places(session, user_id, sessions, deadline)
    return stored if project is None else {place for place in stored if place[2] == project}


async def count_in_inventory(
    session: AsyncSession, *, user_id: str, project: str | None, result: dict[str, Any]
) -> None:
    """Add to the session counts of ``session_erasure.inventory`` the waiting turns with no
    project that an erase of *project* takes."""
    if project is None:
        return
    listed = {entry["sessionId"]: entry for entry in result["sessions"]}
    followers = await loose_rows(session, user_id=user_id, project=project)
    row_ids = [row_id for row_id, sid, _ in followers if sid in listed]
    for chunk in batched(row_ids, IDS_PER_STATEMENT):
        statement = select(
            SessionMemory.sessionId,
            SessionMemory.ts,
            SessionMemory.originClass,
            SessionMemory.sessionKind,
        ).where(SessionMemory.userId == user_id, SessionMemory.id.in_(chunk))
        for sid, ts, origin, kind in await session.execute(statement):
            entry = listed[sid]
            entry["rowCount"] += 1
            entry["firstTs"] = min(entry["firstTs"], ts)
            entry["lastTs"] = max(entry["lastTs"], ts)
            for key, label in (
                ("tierCounts", "working"),
                ("originClassCounts", origin or "unknown"),
                ("sessionKindCounts", kind or "unknown"),
            ):
                entry[key][label] = entry[key].get(label, 0) + 1
    result["sessions"].sort(key=lambda entry: entry["sessionId"])
    result["sessions"].sort(key=lambda entry: entry["lastTs"], reverse=True)
