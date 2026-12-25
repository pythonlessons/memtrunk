"""An add-on with its own table, and scenarios of a user purge. SQLite and PostgreSQL share them."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from sqlalchemy import Column, Integer, MetaData, String, Table, func, insert, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memtrunk_memory.repositories import purge
from memtrunk_memory.repositories.erase_guard import (
    SourceErasedError,
    require_no_erase,
    require_sources,
    surviving_turns,
)
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    MemoryCaptureTurn,
    MemoryConcept,
    MemoryEntityMention,
    MemoryInjectionEvent,
    MemoryInjectionSignal,
    MemoryLabelStat,
    SessionMemory,
    SessionMemoryChunk,
)
from tests.capture_support import capture_turn

USER = "purged-user"
OTHER = "other-user"
TS = "2026-01-01T00:00:00.000Z"
NOTES = Table(
    "addon_purge_note",
    MetaData(),
    Column("id", Integer, primary_key=True),
    Column("userId", String, nullable=False),
)
SOURCES: tuple[Any, ...] = (MemoryCaptureTurn, SessionMemory, MemoryInjectionEvent)
# The table that the drain reaches after each source table.
NEXT = {
    MemoryCaptureTurn: SessionMemory,
    SessionMemory: purge._PURGE_MODELS[purge._PURGE_MODELS.index(SessionMemory) + 1],
    MemoryInjectionEvent: purge._PURGE_MODELS[purge._PURGE_MODELS.index(MemoryInjectionEvent) + 1],
}
CHILDREN: tuple[Any, ...] = (SessionMemoryChunk, MemoryConcept, MemoryEntityMention)

Sessionmaker = async_sessionmaker[AsyncSession]


async def _rows_of(session: AsyncSession, model: Any, user_id: str) -> int:
    statement = select(func.count()).select_from(model).where(model.userId == user_id)
    return await session.scalar(statement) or 0


class Addon(extensions._NoErasure):
    """Records the source rows that each ``erase_user`` call can still read, then erases."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, ...]] = []
        self.fail_on: int | None = None
        self.inside: Callable[[], Awaitable[None]] | None = None

    async def erase_user(self, session: AsyncSession, *, user_id: str) -> None:
        self.calls.append(tuple([await _rows_of(session, m, user_id) for m in SOURCES]))
        if len(self.calls) == self.fail_on:
            raise RuntimeError("the add-on failed")
        if self.inside is not None:
            await self.inside()
        await session.execute(NOTES.delete().where(NOTES.c.userId == user_id))


def register(monkeypatch: pytest.MonkeyPatch) -> Addon:
    addon = Addon()
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [MemoryExtension(erasure=addon)])
    return addon


def memory(user_id: str, content: str = "fact") -> SessionMemory:
    return SessionMemory(userId=user_id, ts=TS, role="user", content=content, enrichedAt=TS)


async def seed_sources(sm: Sessionmaker, user_id: str = USER, count: int = 2) -> None:
    async with sm() as session, session.begin():
        for n in range(count):
            turn = capture_turn(
                userId=user_id, sessionId="s", ts=TS, role="user", content=f"turn {n}"
            )
            event = MemoryInjectionEvent(ts=TS, userId=user_id, outcome="injected")
            session.add_all([turn, memory(user_id), event])


async def notes(sm: Sessionmaker) -> list[str]:
    async with sm() as session:
        return sorted(await session.scalars(select(NOTES.c.userId)))


async def _store(session: AsyncSession) -> None:
    await session.execute(insert(NOTES).values(userId=USER))


async def turn_hook(sm: Sessionmaker) -> None:
    async with sm() as session:
        turn_id = await session.scalar(
            select(MemoryCaptureTurn.id).where(MemoryCaptureTurn.userId == USER).limit(1)
        )
    async with sm() as session, session.begin():
        assert await surviving_turns(session, [(USER, turn_id)]) == {turn_id}
        await _store(session)


async def memory_hook(sm: Sessionmaker) -> None:
    statement = select(SessionMemory.id, SessionMemory.ts, SessionMemory.content)
    async with sm() as session:
        statement = statement.where(SessionMemory.userId == USER).limit(1)
        row = (await session.execute(statement)).mappings().one()
    async with sm() as session, session.begin():
        await require_sources(session, USER, [row])
        await _store(session)


async def event_hook(sm: Sessionmaker) -> None:
    """The check of an ``inblock_dropped`` hook for the owner of the event."""
    columns = (MemoryInjectionEvent.userId, MemoryInjectionEvent.ts)
    async with sm() as session:
        event_id = await session.scalar(
            select(MemoryInjectionEvent.id).where(MemoryInjectionEvent.userId == USER).limit(1)
        )
        statement = select(*columns).where(MemoryInjectionEvent.id == event_id)
        before = (await session.execute(statement)).one()
    async with sm() as session, session.begin():
        await require_no_erase(session, USER)
        if (await session.execute(statement)).one_or_none() != before:
            raise SourceErasedError
        await _store(session)


HOOKS = {MemoryCaptureTurn: turn_hook, SessionMemory: memory_hook, MemoryInjectionEvent: event_hook}


def before_drain(
    monkeypatch: pytest.MonkeyPatch, model: Any, action: Callable[[], Awaitable[None]]
) -> None:
    """Run *action* one time, when the purge starts to drain *model*."""
    real = purge._drain
    pending = [action]

    async def drain(sm: Any, current: Any, *args: Any) -> Any:
        if current is model and pending:
            await pending.pop()()
        return await real(sm, current, *args)

    monkeypatch.setattr(purge, "_drain", drain)


async def _stop() -> None:
    raise RuntimeError("the purge stops here")


async def check_a_hook_row_goes(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, source: Any, *, stops: bool
) -> None:
    register(monkeypatch)
    await seed_sources(sm)
    async with sm() as session, session.begin():
        await session.execute(insert(NOTES).values(userId=OTHER))

    async def hook() -> None:
        await HOOKS[source](sm)
        assert await notes(sm) == [OTHER, USER]

    if stops:
        before_drain(monkeypatch, NEXT[source], _stop)
    before_drain(monkeypatch, source, hook)

    report = await purge.purge_user(sm, USER)

    assert report.failed_table == (NEXT[source].__tablename__ if stops else None)
    assert await notes(sm) == [OTHER]


async def seed_children(sm: Sessionmaker) -> list[int]:
    """Three memories of ``USER`` and one of ``OTHER``, each with one child row of each kind.
    One child of ``OTHER`` names a memory of ``USER``. Returns the ids of ``USER``."""
    async with sm() as session, session.begin():
        rows = [memory(USER), memory(USER), memory(USER), memory(OTHER)]
        session.add_all(rows)
        await session.flush()
        for row in rows:
            session.add_all(_children(row.userId, row.id))
        session.add(MemoryConcept(memoryId=rows[0].id, userId=OTHER, concept="forged"))
        stat = MemoryLabelStat(scopeKind="tier", scopeKey="t", userId=USER, label="neutral")
        stat.lastSeenAt = TS
        session.add(stat)
        session.add(MemoryInjectionSignal(eventId=1, memoryId=rows[0].id, method="none"))
        return [row.id for row in rows[:3]]


def _children(user_id: str, memory_id: int) -> list[Any]:
    return [
        SessionMemoryChunk(memoryId=memory_id, chunkIndex=0, text="part", userId=user_id),
        MemoryConcept(memoryId=memory_id, userId=user_id, concept="word"),
        MemoryEntityMention(entityId=1, memoryId=memory_id, userId=user_id),
    ]


async def child_owners(sm: Sessionmaker, user_id: str) -> list[list[int]]:
    """The memory ids that each child table names for *user_id*."""
    async with sm() as session:
        return [
            sorted(await session.scalars(select(m.memoryId).where(m.userId == user_id)))
            for m in CHILDREN
        ]


async def memory_ids(sm: Sessionmaker, user_id: str) -> set[int]:
    async with sm() as session:
        statement = select(SessionMemory.id).where(SessionMemory.userId == user_id)
        return set(await session.scalars(statement))


async def check_a_stopped_purge_leaves_no_child(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, clear: Callable[[], Awaitable[None]]
) -> None:
    """Stop the purge before each transaction from the first batch of memories to the table after
    them, with one row in each batch. Transactions 1 and 2 are those of the empty excerpt and turn
    tables."""
    real = purge.lock_for_erase
    stopped_in_memories = 0
    for stop_at in range(3, 8):
        await clear()
        ids = await seed_children(sm)
        calls: list[str] = []

        async def lock(session: AsyncSession, user_id: str) -> None:
            calls.append(user_id)
            if len(calls) == stop_at:
                raise RuntimeError("the purge stops here")
            await real(session, user_id)

        monkeypatch.setattr(purge, "lock_for_erase", lock)
        with pytest.raises(purge.MemoryPurgeError) as stopped:
            await purge.delete_by_user(sm, USER, batch=1)
        deleted = stopped.value.deleted
        left = await memory_ids(sm, USER)
        for named in await child_owners(sm, USER):
            assert set(named) <= left, f"child rows without a memory before transaction {stop_at}"
        for model, named in zip(CHILDREN, await child_owners(sm, USER), strict=True):
            table = model.__tablename__
            assert deleted[table] == len(ids) - len(named), f"wrong count of {table}"
        assert deleted["session_memory"] == len(ids) - len(left)
        stopped_in_memories += 0 < len(left) < len(ids)
    assert stopped_in_memories == 2
