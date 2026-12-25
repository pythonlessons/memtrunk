"""The marks of erases, which each process on one PostgreSQL database reads.

A saved recall block is in the memory of one process, so an erase in another process cannot clear
it. The transaction of an erase therefore stores a new random mark for each erased user, so the
mark and the erase commit together. A process reads the marks before it reads memory rows, keeps
them with the saved block and compares them before it sends the block again.

A mark is a row of the settings table with its own key prefix. The key holds a number from 0 to 63
from a hash of the user id, so it names no user. Two users can share a number. An erase of one then
also drops the saved blocks of the other.

With SQLite no mark is written or read.
"""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Collection, Iterator
from contextvars import ContextVar
from uuid import uuid4

from sqlalchemy import event
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import UnboundExecutionError
from sqlalchemy.orm import Session

from ..shared import settings_store
from ..shared.models import MemorySetting
from ..shared.platform.engine import get_memory_engine, get_memory_sessionmaker
from ..shared.platform.logs import logger

_KEYS = tuple(f"memoryEraseMark.{number}" for number in range(64))
_MIXED = "mixed"

# One value for each key, in the order of the keys. A key that has no row gives None.
Marks = tuple[str | None, ...]
# The marks of a read that failed. No block is saved or sent with them.
FAILED: Marks = ()

_HELD: ContextVar[tuple[str, ...]] = ContextVar("memtrunk_erasing_users", default=())


def bucket(user_id: str) -> int:
    """The number of the mark of *user_id*."""
    return hashlib.sha256(user_id.encode()).digest()[0] % len(_KEYS)


def write(session: Session, user_ids: Collection[str]) -> None:
    """Store a new mark for each of *user_ids* in the open transaction of *session*."""
    if not user_ids or session.get_bind(MemorySetting).dialect.name != "postgresql":
        return
    # The flush comes first, so that the mark rows are the last rows that the transaction locks.
    session.flush()
    # One row for each key, in one order for every writer, so that two erases cannot deadlock.
    keys = sorted({_KEYS[bucket(user_id)] for user_id in user_ids})
    statement = insert(MemorySetting).values([{"key": key, "value": uuid4().hex} for key in keys])
    new = {"value": statement.excluded.value}
    session.execute(statement.on_conflict_do_update(index_elements=[MemorySetting.key], set_=new))


@contextlib.contextmanager
def holding(user_ids: Collection[str]) -> Iterator[None]:
    """Mark *user_ids* at each outer commit of a memory session in the block."""
    token = _HELD.set(tuple(user_ids))
    try:
        yield
    finally:
        _HELD.reset(token)


def _before_commit(session: Session) -> None:
    if not (users := _HELD.get()) or session.in_nested_transaction():
        return
    # A session of another database can commit in the block, and it can have no settings table.
    try:
        bind = session.get_bind(MemorySetting)
    except UnboundExecutionError:
        return
    # The pool and not the engine, because a clone with other execution options shares the pool.
    if bind.engine.pool is get_memory_engine().sync_engine.pool:
        write(session, users)


# On the base class, because a sessionmaker that a host installs need not use the pool class.
event.listen(Session, "before_commit", _before_commit)


async def read() -> Marks | None:
    """The marks as they are now. None without PostgreSQL, and ``FAILED`` when the read fails."""
    if get_memory_engine().dialect.name != "postgresql":
        return None
    try:
        async with get_memory_sessionmaker()() as db:
            stored = await settings_store.get_many(db, _KEYS)
        return tuple(stored.get(key) for key in _KEYS)
    except Exception as exc:  # noqa: BLE001 - with unknown marks, no saved block goes out
        logger.warn(f"[memory] erase mark read failed: {type(exc).__name__}")
        return FAILED


def merged(held: Marks | None, new: Marks | None) -> Marks | None:
    """The marks of a block with the rows of two reads. A number that differs between the reads
    matches no later read, so a save never makes the marks of a block newer."""
    if held is None or new is None:
        return None
    return tuple(old if old == late else _MIXED for old, late in zip(held, new, strict=True))


def unchanged(held: Marks | None, now: Marks | None, users: Collection[str] | None) -> bool:
    """Whether no erase of *users* committed between the reads *held* and *now*. *users* None means
    unknown users, so every number counts. *now* None means no PostgreSQL, so no mark can change."""
    if now is None:
        return True
    if held is None or now == FAILED:
        return False
    numbers = range(len(_KEYS)) if users is None else {bucket(user_id) for user_id in users}
    return all(held[number] == now[number] for number in numbers)
