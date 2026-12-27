"""The guard between an erase and a worker that waited for a model call.

A worker reads source rows, calls a model and then writes derived rows. An erase can commit in
between. So each erase takes a lock of the user first, and each such writer checks its sources
under that lock in its write transaction, after its last slow call. A digest takes the lock before
its first insert, with the check of the place of its turns (``require_place``). So an erase waits
from there to its commit.

* ``lock_for_erase`` is the first call of each erase transaction. On PostgreSQL it takes an
  exclusive advisory lock of the user. It waits for the writers that hold the lock, and the next
  statement sees their rows. The wait has a time limit of its own (``lock_wait``). Before
  the lock, the call reads and sets only that limit, and no table.
* A writer takes the same lock in shared mode and never waits. A failed try means that an erase
  holds or waits for the lock, so the writer discards its rows.
* The lock and the read are separate statements, so under READ COMMITTED the read has a new
  snapshot.
* On SQLite both sides take the write lock before the first read.
* PostgreSQL can end an erase because of a deadlock with a writer. ``retry_on_deadlock`` runs
  the erase again.

Lock order. An erase takes this lock before every other lock. A writer takes it at any point,
because it never waits for it, but always before ``graph.upsert_entities``. See the graph lock in
repositories/graph.py.
"""

from __future__ import annotations

import asyncio
import functools
import random
from collections.abc import (
    Awaitable,
    Callable,
    Collection,
    Coroutine,
    Iterable,
    Mapping,
    Sequence,
)
from itertools import batched
from typing import Any, Final, ParamSpec, TypeVar

from sqlalchemy import TextClause, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryCaptureTurn, SessionMemory
from ..shared.platform.logs import logger
from .lock_wait import wait_for_lock
from .session_memory import not_subagent_hidden
from .stored_places import hold_turns
from .unread_turns import digest_turns

P = ParamSpec("P")
R = TypeVar("R")

_DEADLOCK: Final = "40P01"  # the SQLSTATE of PostgreSQL
_ATTEMPTS: Final = 3
_PAUSE_S = 0.2  # the mean wait before the next attempt
_ID_CHUNK: Final = 500  # asyncpg limits the bind parameters of one statement
# ``enrichedAt`` separates a new fact from an erased one that had its id, text and event time.
_IDENTITY: Final = (
    "ts",
    "role",
    "content",
    "project",
    "sessionId",
    "sessionContentId",
    "enrichedAt",
)


class SourceErasedError(Exception):
    """A source row of a derived write is gone, a turn changed its place, or an erase of the user
    runs."""


def retry_on_deadlock(erase: Callable[P, Awaitable[R]]) -> Callable[P, Coroutine[Any, Any, R]]:
    """Run *erase* again when PostgreSQL ends its transaction because of a deadlock, three
    attempts in all. Another error does not run again.

    PostgreSQL rolls the whole transaction back, so an ended attempt leaves nothing in the
    database. *erase* must open its own session, so that each attempt has a new one. The whole
    function runs again, also ``before_erasure``, as when a user sends a failed request again.
    The random wait keeps the same two transactions from meeting again.
    """

    @functools.wraps(erase)
    async def run(*args: P.args, **kwargs: P.kwargs) -> R:
        for attempt in range(1, _ATTEMPTS):
            try:
                return await erase(*args, **kwargs)
            except DBAPIError as exc:
                if getattr(exc.orig, "sqlstate", None) != _DEADLOCK:
                    raise
                logger.warn(
                    f"[memory] an erase met a deadlock in attempt {attempt} of {_ATTEMPTS}, "
                    "it runs again"
                )
                await asyncio.sleep(_PAUSE_S * random.uniform(0.5, 1.5))
        return await erase(*args, **kwargs)

    return run


async def begin_write(session: AsyncSession) -> None:
    """Take the SQLite write lock before the first read of a transaction that will write.

    SQLite starts a transaction as a read. When another process commits before this one's first
    write, the upgrade fails at once with "database is locked" and the busy timeout does not
    apply. BEGIN IMMEDIATE takes the lock first and waits for it. Other databases need nothing.
    """
    connection = await session.connection()
    if connection.dialect.name != "sqlite":
        return
    raw = await connection.get_raw_connection()
    if not getattr(raw.driver_connection, "in_transaction", False):
        await connection.exec_driver_sql("BEGIN IMMEDIATE")


def _erase_lock(function: str, user_id: str) -> tuple[TextClause, dict[str, str]]:
    statement = text(f"SELECT {function}(hashtextextended(:key, 0))")
    return statement, {"key": f"memory-erase:{user_id}"}


async def lock_for_erase(session: AsyncSession, user_id: str) -> None:
    """Wait for the writers of *user_id* and keep new ones out until the transaction ends."""
    if session.get_bind().dialect.name != "postgresql":
        await begin_write(session)
        return
    await wait_for_lock(session, *_erase_lock("pg_advisory_xact_lock", user_id))


async def try_writer_lock(session: AsyncSession, user_id: str) -> bool:
    """Keep an erase of *user_id* out until the transaction ends. False means that an erase holds
    or waits for the lock. It never waits on PostgreSQL, because a writer can hold row locks that
    the erase needs."""
    if session.get_bind().dialect.name != "postgresql":
        await begin_write(session)
        return True
    lock = _erase_lock("pg_try_advisory_xact_lock_shared", user_id)
    return bool(await session.scalar(*lock))


async def require_no_erase(session: AsyncSession, user_id: str) -> None:
    """``try_writer_lock`` for a writer that checks its sources itself."""
    if not await try_writer_lock(session, user_id):
        raise SourceErasedError


async def surviving(
    session: AsyncSession,
    user_id: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    with_hidden: bool = False,
) -> set[int]:
    """The ids of the ``session_memory`` *rows* that still name the row that the worker read.

    A row survives when its id exists for the user and each identity column that it carries has
    the same value. A SQLite file with no table rebuild yet (shared/platform/sqlite_ids.py) can
    give a deleted id to a new row, so the id alone proves nothing. An id that two rows name
    survives only when both rows do. No row survives while an erase of the user runs. A row with
    the hidden subagent marker survives only with *with_hidden*.
    """
    if not rows or not await try_writer_lock(session, user_id):
        return set()
    compared = [name for name in _IDENTITY if any(name in row for row in rows)]
    columns = [getattr(SessionMemory, name) for name in compared]
    found: dict[int, Mapping[Any, Any]] = {}
    for chunk in batched([row["id"] for row in rows], _ID_CHUNK):
        statement = select(SessionMemory.id, *columns).where(
            SessionMemory.userId == user_id, SessionMemory.id.in_(chunk)
        )
        if not with_hidden:
            statement = statement.where(not_subagent_hidden(user_id))
        found.update({row.id: row._mapping for row in await session.execute(statement)})
    gone = {
        row["id"]
        for row in rows
        if (stored := found.get(row["id"])) is None
        or any(stored[name] != row[name] for name in compared if name in row)
    }
    return {row["id"] for row in rows} - gone


async def shown_fact_rows(
    session: AsyncSession, user_id: str, contents: Mapping[int, str]
) -> list[Mapping[Any, Any]]:
    """The latest facts and procedures of *user_id* that a prompt shows, as the *shown* rows of
    ``require_sources``, so an erase of one discards the result. *contents* maps the id of each to
    the text that was read. A SQLite file with no table rebuild yet (shared/platform/sqlite_ids.py) can
    give a deleted id to a new row, so a row with another text is left out."""
    columns = [getattr(SessionMemory, name) for name in _IDENTITY]
    statement = select(SessionMemory.id, *columns).where(
        SessionMemory.userId == user_id,
        SessionMemory.tier.in_(("semantic", "procedural")),
        SessionMemory.isLatest.is_(True),
        SessionMemory.id.in_(list(contents)),
        not_subagent_hidden(user_id),
    )
    rows = (await session.execute(statement)).mappings()
    return [row for row in rows if row["content"] == contents[row["id"]]]


async def require_sources(
    session: AsyncSession,
    user_id: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    shown: Sequence[Mapping[str, Any]] = (),
) -> None:
    """Raise ``SourceErasedError`` unless every one of *rows* and *shown* survives (see
    ``surviving``).

    *shown* holds the facts of a prompt. A retirement can give such a fact the hidden subagent
    marker, and that is no erase. So their check reads hidden rows too.
    """
    for group, with_hidden in ((rows, False), (shown, True)):
        alive = await surviving(session, user_id, group, with_hidden=with_hidden)
        if {row["id"] for row in group} - alive:
            raise SourceErasedError


async def require_place(
    session: AsyncSession,
    user_id: str,
    session_id: str,
    project: str | None,
    turn_ids: Collection[int],
) -> None:
    """Raise ``SourceErasedError`` when an unread turn of *turn_ids* no longer belongs to
    *project*, also when its row did not change, and when an erase of the user runs.

    A turn with no project belongs to a place that a delete can change (``unread_turns``). This
    reads the place as the digest run read it. So the same place passes, also when a sweep stored
    it meanwhile. Call it before the transaction inserts a row, because a new row can place a turn.
    It takes the erase lock in shared mode, so an erase waits until the transaction ends. No model
    call may follow it in that transaction.
    """
    await require_no_erase(session, user_id)
    turns = await digest_turns(session, user_id, [session_id])
    rows = await session.execute(select(turns.c.id, turns.c.placed))
    if {turn_id for turn_id, placed in rows if placed != project}.intersection(turn_ids):
        raise SourceErasedError


async def surviving_turns(
    session: AsyncSession, turns: Iterable[tuple[str, int]], *, hold: bool = False
) -> set[int]:
    """The ids of the captured *turns* (``(userId, id)``) that still exist. SQLite never reuses
    an id of that table. No turn of a user survives while an erase of that user runs.

    With *hold* no other transaction deletes a returned turn before the caller commits. A caller
    that writes a memory row of the turn needs this, so that the row gets the stored place."""
    by_user: dict[str, list[int]] = {}
    for user_id, turn_id in turns:
        by_user.setdefault(user_id, []).append(turn_id)
    free = [user_id for user_id in by_user if await try_writer_lock(session, user_id)]
    if hold:
        # One call for all users, so that the locks follow the id order.
        await hold_turns(session, [turn_id for user_id in free for turn_id in by_user[user_id]])
    found: set[int] = set()
    for user_id in free:
        for chunk in batched(by_user[user_id], _ID_CHUNK):
            statement = select(MemoryCaptureTurn.id).where(
                MemoryCaptureTurn.userId == user_id, MemoryCaptureTurn.id.in_(chunk)
            )
            found.update(await session.scalars(statement))
    return found
