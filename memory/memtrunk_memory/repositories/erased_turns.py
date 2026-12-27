"""The waiting turns with no project when their earlier turn is deleted.

Such a turn belongs to the project of an earlier turn (``unread_turns``). A delete of the earlier
turn passes it to a project before it. So each delete first writes its place on it.

* The retention sweep stores the place (``keep_places``, ``stored_places``), before it deletes
  memory rows, captured turns or archive rows. It never writes the project, so no text becomes
  visible to more people.
* An erase of a project writes the project on each turn of that project (``claim_loose_turns``).
  The delete in the same transaction takes each such row.

A turn waits while its tier is ``working``, also after a digest withheld it. The history decides
its place: the stored rows, the archive rows and the captured turns with no memory row
(``turn_history``). A digest places a turn by the same history. Where the stored rows alone name the
erased project and the history names another one, the erase stores that other place on the turn. So
the erase takes no turn of another project. Nothing here returns the text of a turn.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Collection, Sequence
from itertools import batched
from typing import Any, Final

from sqlalchemy import ColumnElement, Select, and_, or_, select, text, true, union, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import (
    MemoryCaptureTurn,
    SessionMemory,
    SessionMemoryArchive,
    SessionMemoryChunk,
)
from ..shared.platform.logs import logger
from .erase_guard import try_writer_lock
from .lock_wait import wait_for_lock
from .stored_places import has_read_row
from .turn_history import ARCHIVE_IDS, UNSTORED, turn_history
from .unread_turns import (
    IDS_PER_STATEMENT,
    SESSIONS_PER_PASS,
    SESSIONS_PER_STATEMENT,
    loose_places,
    placed_turns,
)

# (row id in its table, session, project that it belongs to)
Place = tuple[int, str, str]
# The sessions that ``session_erasure.inventory`` lists.
_LISTED: Final = 200
# A person waits for a count, and a large store needs many passes.
_COUNT_SECONDS: Final = 2.0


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
            (MemoryCaptureTurn, UNSTORED),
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
    row with *project* as its project or stored place, or with any. ``_waiting_tables`` says what
    *copies* adds."""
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
                or_(model.project.is_not(None), model.placedProject.is_not(None))
                if project is None
                else or_(model.project == project, model.placedProject == project),
            )
            for model in (SessionMemory, SessionMemoryArchive, MemoryCaptureTurn)
        ]
        found.update(await session.scalars(union(*holds)))
    return sorted(found)


def _in_table(number: int) -> tuple[Any, int]:
    """The table and the row id of *number*, an id of the history."""
    if number > ARCHIVE_IDS:
        return SessionMemoryArchive, number - ARCHIVE_IDS
    return (SessionMemory, number) if number > 0 else (MemoryCaptureTurn, -number)


async def _places(
    session: AsyncSession, user_id: str, session_ids: Sequence[str], deadline: float | None = None
) -> dict[Any, set[Place]]:
    """The waiting turns with no project of the sessions, placed by the history, by the table that
    holds each. After *deadline* it raises ``TimeoutError`` before the next pass."""
    places: dict[Any, set[Place]] = defaultdict(set)
    for chunk in batched(session_ids, SESSIONS_PER_PASS):
        _in_time(deadline)
        history = turn_history(user_id, chunk, waiting=True)
        turns = placed_turns(user_id, chunk, history=history.c)
        statement = select(turns.c.id, turns.c.session_id, turns.c.placed).where(
            turns.c.project.is_(None), turns.c.placed.is_not(None)
        )
        for number, sid, owner in await session.execute(statement):
            model, row_id = _in_table(number)
            places[model].add((row_id, sid, owner))
    return places


async def _write(
    session: AsyncSession,
    user_id: str,
    writes: dict[tuple[Any, str, str], list[int]],
) -> None:
    """Write each (table, column, project) of *writes* on its rows, and on the captured turns of
    those rows. A project also goes to the chunks."""
    for (model, column, project), row_ids in writes.items():
        value = {column: project}
        for chunk in batched(sorted(row_ids), IDS_PER_STATEMENT):
            own = (model.userId == user_id, model.id.in_(chunk))
            await session.execute(update(model).where(*own).values(value))
            if model is MemoryCaptureTurn:
                continue
            if model is SessionMemory and column == "project":
                await session.execute(
                    update(SessionMemoryChunk)
                    .where(
                        SessionMemoryChunk.userId == user_id,
                        SessionMemoryChunk.memoryId.in_(chunk),
                    )
                    .values(value)
                )
            await session.execute(
                update(MemoryCaptureTurn)
                .where(
                    MemoryCaptureTurn.userId == user_id,
                    MemoryCaptureTurn.id.in_(select(model.sessionContentId).where(*own)),
                )
                .values(value)
            )


async def claim_loose_turns(
    session: AsyncSession,
    *,
    user_id: str,
    project: str | None,
    session_ids: Collection[str] | None = None,
) -> None:
    """Write *project* on the waiting turns with no project that belong to it, in the sessions of
    *session_ids* or in all of them. The caller deletes them in the same transaction. A turn that
    only the stored rows put there stays, and it gets the place of the history, not its project.
    The group with no project claims nothing. The caller holds the erase lock and commits."""
    if project is None:
        return
    sessions = await _sessions(session, user_id, project, copies=True, session_ids=session_ids)
    by_rows = await loose_places(session, user_id=user_id, session_ids=sessions, stored_only=True)
    in_rows = {row_id for row_id, _, owner in by_rows if owner == project}
    writes: dict[tuple[Any, str, str], list[int]] = defaultdict(list)
    for model, places in (await _places(session, user_id, sessions)).items():
        for row_id, _, owner in places:
            if owner == project:
                writes[model, "project", owner].append(row_id)
            elif model is SessionMemory and row_id in in_rows:
                writes[model, "placedProject", owner].append(row_id)
    await _write(session, user_id, writes)
    # A captured turn whose read memory row is in the archive is not in the history. It goes with
    # the project all the same, as in the project delete of the inbox.
    rest = update(MemoryCaptureTurn).where(
        MemoryCaptureTurn.userId == user_id,
        MemoryCaptureTurn.project.is_(None),
        MemoryCaptureTurn.placedProject == project,
        ~has_read_row(),
    )
    if session_ids is not None:
        rest = rest.where(MemoryCaptureTurn.sessionId.in_(session_ids))
    await session.execute(rest.values(project=project))


async def keep_places(
    session: AsyncSession,
    clause: ColumnElement[bool],
    limit: int,
    *,
    model: type[SessionMemory | SessionMemoryArchive | MemoryCaptureTurn] = SessionMemory,
) -> tuple[list[int], ColumnElement[bool]]:
    """The ids of one retention batch of at most *limit* rows of *model* that match *clause*, and
    the clause of its delete. Before it returns, it stores the place of each waiting turn that
    belongs to one of those rows, so the delete changes the place of no turn. Call it in the
    transaction of the delete. A batch with no waiting turn with no project in its sessions runs one
    statement more than the read of the ids, and on PostgreSQL also those of ``_lock_places``.

    The rows of a user whose erase runs are not in the batch. A failed statement raises, and the
    caller then commits nothing."""
    while ids := list(await session.scalars(select(model.id).where(clause).limit(limit))):
        if not (busy := await _store_places(session, ids, model)):
            return ids, clause
        # Each pass leaves out one more user, so the loop ends.
        clause = and_(clause, model.userId.not_in(busy))
    return [], clause


async def _store_places(
    session: AsyncSession,
    ids: Sequence[int],
    model: type[SessionMemory | SessionMemoryArchive | MemoryCaptureTurn] = SessionMemory,
) -> set[str]:
    """The work of ``keep_places`` for the rows *ids* of *model*. It returns the users whose erase
    runs, and then it writes nothing."""
    await _lock_places(session)
    captured = model is MemoryCaptureTurn
    places = or_(model.project.is_not(None), model.placedProject.is_not(None))
    if captured:
        places = and_(places, UNSTORED)
    doomed = select(model.userId, model.sessionId).where(model.id.in_(ids), places).distinct().cte()
    found = [_waits_in(doomed, table, waits) for table, waits in _waiting_tables(copies=True)]
    sessions: dict[str, list[str]] = defaultdict(list)
    for user_id, session_id in await session.execute(union(*found)):
        sessions[user_id].append(session_id)
    if not sessions:
        return set()
    if busy := {user for user in sorted(sessions) if not await try_writer_lock(session, user)}:
        return busy
    if model is SessionMemory:
        # The doomed rows are locked first, in id order, as the writers that stamp rows lock them.
        rows = select(SessionMemory.id).where(SessionMemory.id.in_(ids)).order_by(SessionMemory.id)
        await session.execute(rows.with_for_update())
    await _lock_captures(session, sessions, ids if captured else ())
    # The doomed rows by their ids in the history (``turn_history``).
    if model is SessionMemoryArchive:
        gone = {ARCHIVE_IDS + number for number in ids}
    else:
        gone = {-number for number in ids} if captured else set(ids)
    for user_id in sorted(sessions):
        writes: dict[tuple[Any, str, str], list[int]] = defaultdict(list)
        for chunk in batched(sorted(sessions[user_id]), SESSIONS_PER_PASS):
            for table, row_id, place in await _through(session, user_id, chunk, gone):
                writes[table, "placedProject", place].append(row_id)
        await _write(session, user_id, writes)
    return set()


async def _lock_places(session: AsyncSession) -> None:
    """Let one retention batch at a time run, until its transaction ends. A memory batch locks memory
    rows and captured turns in one order, and a capture batch in the other. A memory batch also
    writes places on archive rows that an archive batch deletes. A batch that stores no place locks
    rows too, with its delete. So each batch takes this lock before its first row lock."""
    if session.get_bind().dialect.name == "postgresql":
        statement = text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))")
        await wait_for_lock(session, statement, {"key": "memory-retention-places"})


def _waits_in(doomed: Any, table: Any, waits: ColumnElement[bool]) -> Select[Any]:
    """The sessions of *doomed* that hold a turn of *table* which waits and has no place."""
    of_session = (
        table.userId == doomed.c.userId,
        table.sessionId == doomed.c.sessionId,
        table.project.is_(None),
        table.placedProject.is_(None),
        waits,
    )
    found = select(doomed.c.userId, doomed.c.sessionId)
    # The archive has no index on the session, so one join reads it one time.
    if table is SessionMemoryArchive:
        return found.join_from(doomed, table, and_(*of_session))
    # The OFFSET keeps PostgreSQL from a join. Without statistics that join can read the whole table
    # for each session.
    probe = select(table.id).where(*of_session).correlate(doomed).offset(0)
    return found.where(probe.exists())


async def _lock_captures(
    session: AsyncSession, sessions: dict[str, list[str]], doomed: Sequence[int]
) -> None:
    """Lock the captured turns of *sessions* that can need a place, and the *doomed* captured turns,
    before the places are read. The enrichment holds a share lock on a captured turn from before it
    checks that the turn exists until its commit (``stored_places.hold_turns``). So one of the two
    sees the other. Both lock in the order of the turn id, so they cannot deadlock. SQLite has one
    writer, so it needs no lock.

    The locks of one batch, in order: the lock of ``_lock_places``, the erase lock of each user in
    shared mode, with no wait, the memory rows of a memory batch, these captured turns, then the rows
    that get a place. A batch of the parked expiry holds the mirror rows of the user before all of
    them. When a turn waits, the delete of a capture batch takes only turns that are locked here."""
    if session.get_bind().dialect.name != "postgresql":
        return
    # One statement for all rows, because a second statement would break the id order.
    of_batch = or_(
        *(
            and_(MemoryCaptureTurn.userId == user_id, MemoryCaptureTurn.sessionId.in_(session_ids))
            for user_id, session_ids in sessions.items()
        )
    )
    needs = and_(
        of_batch, MemoryCaptureTurn.project.is_(None), MemoryCaptureTurn.placedProject.is_(None)
    )
    if doomed:
        needs = or_(needs, MemoryCaptureTurn.id.in_(doomed))
    statement = select(MemoryCaptureTurn.id).where(needs)
    await session.execute(statement.order_by(MemoryCaptureTurn.id).with_for_update())


async def _through(
    session: AsyncSession, user_id: str, session_ids: Sequence[str], gone: set[int]
) -> list[tuple[Any, int, str]]:
    """(table, row id, place) of each waiting turn with no project and no stored place that
    belongs to one of the rows *gone*, by the history or by the stored rows. *gone* holds ids of
    the history. The place is the one of the history."""

    async def loose(history: Any = None) -> Sequence[Any]:
        turns = placed_turns(user_id, session_ids, history=history)
        statement = select(turns.c.id, turns.c.anchor, turns.c.placed).where(
            turns.c.project.is_(None), turns.c.stored.is_(None), turns.c.placed.is_not(None)
        )
        return (await session.execute(statement)).all()

    # Only memory rows place by the stored rows alone, not captured turns or archive rows.
    by_rows = 0 < max(gone) < ARCHIVE_IDS
    in_rows = {row.id for row in await loose() if row.anchor in gone} if by_rows else set()
    through = []
    for row in await loose(turn_history(user_id, session_ids, waiting=True).c):
        model, row_id = _in_table(row.id)
        if row.anchor in gone or (model is SessionMemory and row_id in in_rows):
            through.append((model, row_id, row.placed))
    return through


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
    project that an erase of *project* takes. A session with no row of the project enters the
    list when a turn has the project as its stored place. The list keeps its limit. A session that
    the limit cut off does not enter it, because the list would not count its rows."""
    if project is None:
        return
    listed = {entry["sessionId"]: entry for entry in result["sessions"]}
    stored = select(SessionMemory.sessionId).where(
        SessionMemory.userId == user_id, SessionMemory.placedProject == project
    )
    held = {sid for sid in await session.scalars(stored.distinct()) if sid is not None}
    stored_only = held - set(listed)
    for sids in batched(stored_only, SESSIONS_PER_STATEMENT):
        of_project = select(SessionMemory.sessionId).where(
            SessionMemory.userId == user_id,
            SessionMemory.project == project,
            SessionMemory.sessionId.in_(sids),
        )
        stored_only -= set(await session.scalars(of_project.distinct()))
    followers = await loose_rows(
        session, user_id=user_id, project=project, session_ids=stored_only | set(listed)
    )
    row_ids = [row_id for row_id, _, _ in followers]
    for chunk in batched(row_ids, IDS_PER_STATEMENT):
        statement = select(
            SessionMemory.sessionId,
            SessionMemory.ts,
            SessionMemory.originClass,
            SessionMemory.sessionKind,
            SessionMemory.placedProject,
        ).where(SessionMemory.userId == user_id, SessionMemory.id.in_(chunk))
        for sid, ts, origin, kind, place in await session.execute(statement):
            if (entry := listed.get(sid)) is None:
                # Only a stored place lists a session that has no row of the project.
                if place != project:
                    continue
                entry = listed[sid] = {
                    "sessionId": sid,
                    "rowCount": 0,
                    "firstTs": ts,
                    "lastTs": ts,
                    "tierCounts": {},
                    "originClassCounts": {"unknown": 0},
                    "sessionKindCounts": {"unknown": 0},
                }
                result["sessions"].append(entry)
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
    result["truncated"] = result["truncated"] or len(result["sessions"]) > _LISTED
    del result["sessions"][_LISTED:]
