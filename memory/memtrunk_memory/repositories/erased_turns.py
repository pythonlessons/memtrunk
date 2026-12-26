"""The waiting turns with no project keep their project when their earlier turn is deleted.

Such a turn belongs to the project of an earlier turn (``unread_turns``). A delete of the earlier
turn passes it to a project before it. So an erase of a project and a batch of the retention sweep
first write the project on it, and each later read finds it by the project.

A turn waits while its tier is ``working``, also after a digest withheld it. The history decides
its project: the stored rows, the archive rows and the captured turns with no memory row. A digest
places a turn by the stored rows only. Where they name the erased project and the history names
another one, the erase writes that other project on the turn. So no digest moves it, and the erase
takes no turn of another project. Nothing here returns the text of a turn.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Collection, Sequence
from itertools import batched
from typing import Any, Final

from sqlalchemy import (
    BigInteger,
    ColumnElement,
    Subquery,
    and_,
    literal,
    null,
    select,
    true,
    union,
    union_all,
    update,
)
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import (
    MemoryCaptureTurn,
    SessionMemory,
    SessionMemoryArchive,
    SessionMemoryChunk,
)
from ..shared.platform.logs import logger
from .enrichment_backlog import _ARCHIVED_TURN
from .erase_guard import try_writer_lock
from .unread_turns import (
    IDS_PER_STATEMENT,
    SESSIONS_PER_PASS,
    SESSIONS_PER_STATEMENT,
    loose_places,
    placed_turns,
)

# (row id in its table, session, project that it belongs to)
Place = tuple[int, str, str]
# The history gives one id to each row: a memory id as it is, a captured turn id as a negative
# number and an archive id above this one.
_ARCHIVE_IDS: Final = 2**40
# A person waits for a count, and a large store needs many passes.
_COUNT_SECONDS: Final = 2.0

_NO_ROW = ~(
    select(SessionMemory.id).where(SessionMemory.sessionContentId == MemoryCaptureTurn.id).exists()
)


def _history(user_id: str, session_ids: Sequence[str]) -> Subquery:
    """The rows of the sessions that place a turn or wait. Each waiting row reads as unread. At
    one time a captured turn comes after each row, because its own row gets a higher id."""
    legs = [
        select(
            number.label("id"),
            seq.label("seq"),
            literal(inbox).label("inbox"),
            model.userId,
            model.sessionId,
            model.ts,
            model.project,
            model.role,
            model.sessionKind,
            tier.label("tier"),
            null().label("consolidatedAt"),
            literal("").label("content"),
        ).where(model.userId == user_id, model.sessionId.in_(session_ids), extra)
        for model, number, seq, inbox, tier, extra in (
            (SessionMemory, SessionMemory.id, SessionMemory.id, 0, SessionMemory.tier, true()),
            (
                SessionMemoryArchive,
                literal(_ARCHIVE_IDS, BigInteger) + SessionMemoryArchive.id,
                SessionMemoryArchive.memoryId,
                0,
                SessionMemoryArchive.tier,
                true(),
            ),
            (
                MemoryCaptureTurn,
                -MemoryCaptureTurn.id,
                MemoryCaptureTurn.id,
                1,
                literal("working"),
                _NO_ROW & ~_ARCHIVED_TURN,
            ),
        )
    ]
    return union_all(*legs).subquery()


def _in_time(deadline: float | None) -> None:
    """Raise ``TimeoutError`` after *deadline*, a time of ``time.monotonic``."""
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError


def _waiting_tables(*, copies: bool) -> list[tuple[Any, ColumnElement[bool]]]:
    """The tables that hold waiting turns, each with its rule. With *copies* an archive row and a
    captured turn with no memory row count too."""
    tables: list[tuple[Any, ColumnElement[bool]]] = [
        (SessionMemory, SessionMemory.tier == "working")
    ]
    if copies:
        tables += [
            (SessionMemoryArchive, SessionMemoryArchive.tier == "working"),
            (MemoryCaptureTurn, _NO_ROW & ~_ARCHIVED_TURN),
        ]
    return tables


async def _sessions(
    session: AsyncSession,
    user_id: str,
    project: str | None,
    *,
    copies: bool,
    session_ids: Collection[str] | None,
    deadline: float | None = None,
) -> list[str]:
    """The sessions, of *session_ids* or of all, that hold a waiting turn with no project and a
    row of *project*, or of any project. ``_waiting_tables`` says what *copies* adds."""
    waiting: Any = union(
        *(
            select(model.sessionId)
            .distinct()
            .where(
                model.userId == user_id,
                model.project.is_(None),
                model.sessionId.is_not(None),
                waits,
                true() if session_ids is None else model.sessionId.in_(session_ids),
            )
            for model, waits in _waiting_tables(copies=copies)
        )
    )
    found: set[str] = set()
    for chunk in batched(await session.scalars(waiting), SESSIONS_PER_STATEMENT):
        _in_time(deadline)
        holds = [
            select(model.sessionId).where(
                model.userId == user_id,
                model.sessionId.in_(chunk),
                model.project.is_not(None) if project is None else model.project == project,
            )
            for model in (SessionMemory, SessionMemoryArchive, MemoryCaptureTurn)
        ]
        found.update(await session.scalars(union(*holds)))
    return sorted(found)


async def _places(
    session: AsyncSession, user_id: str, session_ids: Sequence[str], deadline: float | None = None
) -> dict[Any, set[Place]]:
    """The waiting turns with no project of the sessions, placed by the history, by the table that
    holds each. After *deadline* it raises ``TimeoutError`` before the next pass."""
    places: dict[Any, set[Place]] = defaultdict(set)
    for chunk in batched(session_ids, SESSIONS_PER_PASS):
        _in_time(deadline)
        turns = placed_turns(user_id, chunk, history=_history(user_id, chunk).c)
        statement = select(turns.c.id, turns.c.session_id, turns.c.placed).where(
            turns.c.project.is_(None), turns.c.placed.is_not(None)
        )
        for number, sid, owner in await session.execute(statement):
            if number > _ARCHIVE_IDS:
                places[SessionMemoryArchive].add((number - _ARCHIVE_IDS, sid, owner))
            elif number > 0:
                places[SessionMemory].add((number, sid, owner))
            else:
                places[MemoryCaptureTurn].add((-number, sid, owner))
    return places


async def claim_loose_turns(
    session: AsyncSession,
    *,
    user_id: str,
    project: str | None,
    session_ids: Collection[str] | None = None,
) -> None:
    """Write *project* on the waiting turns with no project that belong to it, in the sessions of
    *session_ids* or in all of them. A turn that only the stored rows put there gets the project
    of the history. The group with no project claims nothing. The caller holds the erase lock and
    commits."""
    if project is None:
        return
    sessions = await _sessions(session, user_id, project, copies=True, session_ids=session_ids)
    await _write_places(session, user_id, sessions, {project})


async def keep_places(session: AsyncSession, ids: Sequence[int]) -> bool:
    """``claim_loose_turns`` for a retention batch, which deletes the memory rows *ids*. Call it
    before the delete, in the same transaction. A batch with no waiting turn with no project in
    its sessions runs one statement.

    False means that an erase of one of these users runs, and the caller then deletes nothing. A
    failed statement raises, and the caller then commits nothing."""
    doomed = (
        select(SessionMemory.userId, SessionMemory.sessionId, SessionMemory.project)
        .where(SessionMemory.id.in_(ids), SessionMemory.project.is_not(None))
        .distinct()
        .cte()
    )
    found = [
        select(doomed.c.userId, doomed.c.sessionId, doomed.c.project)
        .join_from(
            doomed,
            model,
            and_(model.userId == doomed.c.userId, model.sessionId == doomed.c.sessionId),
        )
        .where(model.project.is_(None), waits)
        for model, waits in _waiting_tables(copies=True)
    ]
    sessions: dict[str, set[str]] = defaultdict(set)
    projects: dict[str, set[str]] = defaultdict(set)
    for user_id, session_id, project in await session.execute(union(*found)):
        sessions[user_id].add(session_id)
        projects[user_id].add(project)
    if not sessions:
        return True
    for user_id in sorted(sessions):
        if not await try_writer_lock(session, user_id):
            return False
    # The doomed rows are locked first, in id order, as the writers that stamp rows lock them.
    rows = select(SessionMemory.id).where(SessionMemory.id.in_(ids)).order_by(SessionMemory.id)
    await session.execute(rows.with_for_update())
    for user_id in sorted(sessions):
        await _write_places(session, user_id, sorted(sessions[user_id]), projects[user_id])
    return True


async def _write_places(
    session: AsyncSession, user_id: str, sessions: Sequence[str], projects: Collection[str]
) -> None:
    """Write its project on each waiting turn with no project of the *sessions* that belongs to
    one of the *projects*."""
    by_rows = await loose_places(session, user_id=user_id, session_ids=sessions)
    stored = {row_id for row_id, _, owner in by_rows if owner in projects}
    writes: dict[tuple[Any, str], list[int]] = defaultdict(list)
    for model, places in (await _places(session, user_id, sessions)).items():
        for row_id, _, owner in places:
            if owner in projects or (model is SessionMemory and row_id in stored):
                writes[model, owner].append(row_id)
    for (model, owner), row_ids in writes.items():
        for chunk in batched(sorted(row_ids), IDS_PER_STATEMENT):
            own = (model.userId == user_id, model.id.in_(chunk))
            await session.execute(update(model).where(*own).values(project=owner))
            if model is MemoryCaptureTurn:
                continue
            if model is SessionMemory:
                await session.execute(
                    update(SessionMemoryChunk)
                    .where(
                        SessionMemoryChunk.userId == user_id,
                        SessionMemoryChunk.memoryId.in_(chunk),
                    )
                    .values(project=owner)
                )
            await session.execute(
                update(MemoryCaptureTurn)
                .where(
                    MemoryCaptureTurn.userId == user_id,
                    MemoryCaptureTurn.id.in_(select(model.sessionContentId).where(*own)),
                )
                .values(project=owner)
            )


async def loose_rows(
    session: AsyncSession,
    *,
    user_id: str,
    project: str | None = None,
    session_ids: Collection[str] | None = None,
) -> set[Place]:
    """The waiting memory rows with no project that an erase of *project* takes, for a count.
    Without *project*, those of each project. A user with no waiting row runs one statement.

    A read that fails or takes too long gives no row, so the stored counts stay. It runs in a
    savepoint, because PostgreSQL aborts the whole transaction on a statement error."""
    try:
        async with session.begin_nested():
            deadline = time.monotonic() + _COUNT_SECONDS
            sessions = await _sessions(
                session,
                user_id,
                project,
                copies=False,
                session_ids=session_ids,
                deadline=deadline,
            )
            found = (await _places(session, user_id, sessions, deadline))[SessionMemory]
    except Exception as exc:  # noqa: BLE001 - the stored counts stay
        logger.warn(f"[MemoryOverview] waiting turns not counted: {type(exc).__name__}")
        return set()
    return found if project is None else {place for place in found if place[2] == project}


async def count_in_inventory(
    session: AsyncSession, *, user_id: str, project: str | None, result: dict[str, Any]
) -> None:
    """Add to the session counts of ``session_erasure.inventory`` the waiting turns with no
    project that an erase of *project* takes."""
    if project is None:
        return
    listed = {entry["sessionId"]: entry for entry in result["sessions"]}
    followers = await loose_rows(session, user_id=user_id, project=project, session_ids=listed)
    row_ids = [row_id for row_id, _, _ in followers]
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
