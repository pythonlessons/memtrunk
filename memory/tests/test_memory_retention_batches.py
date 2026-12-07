"""The retention sweep deletes in committed batches and stops at its batch and time budget."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared import extensions, knob_store, settings_store
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    MemoryConcept,
    MemoryEntityMention,
    SessionMemory,
    SessionMemoryChunk,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

MODES = ["active-days", "calendar-days"]


def _stamp(days_ago: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _turn(content: str, *, days_ago: float, project: str = "/p", **extra: Any) -> SessionMemory:
    return SessionMemory(
        userId="a",
        project=project,
        sessionId=None,
        ts=_stamp(days_ago),
        tier="working",
        role="user",
        content=content,
        enrichedAt=_stamp(days_ago),
        **extra,
    )


async def _configure(mode: str) -> None:
    async with get_memory_sessionmaker()() as session:
        for key, value in {
            "memoryRetentionDays": 1,
            "memoryRetentionMode": mode,
            "memoryConsolidationEnabled": False,
        }.items():
            await settings_store.upsert_key(session, key, value)
        await session.commit()
    await knob_store.reload()


async def _seed(*rows: SessionMemory) -> list[int]:
    async with get_memory_sessionmaker()() as session:
        session.add_all(rows)
        await session.commit()
        return [row.id for row in rows]


async def _contents() -> set[str]:
    async with get_memory_sessionmaker()() as session:
        return set(await session.scalars(select(SessionMemory.content)))


async def _count(model: Any) -> int:
    async with get_memory_sessionmaker()() as session:
        return await session.scalar(select(func.count()).select_from(model)) or 0


@pytest.fixture
def small_batches(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Batches of two rows. The list records how many rows each batch of ``delete_old`` and
    ``delete_expired_in_scope`` deleted."""
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 2)
    sizes: list[int] = []

    def record(name: str) -> None:
        original = getattr(session_memory, name)

        async def wrapper(*args: Any, **kwargs: Any) -> int:
            deleted = await original(*args, **kwargs)
            sizes.append(deleted)
            return deleted

        monkeypatch.setattr(session_memory, name, wrapper)

    record("delete_old")
    record("delete_expired_in_scope")
    return sizes


@pytest.mark.parametrize("mode", MODES)
async def test_a_backlog_drains_in_batches_and_the_short_batch_ends_it(
    db_engine, small_batches: list[int], mode: str
) -> None:
    await _configure(mode)
    await _seed(*(_turn(f"old-{n}", days_ago=10) for n in range(5)), _turn("new", days_ago=0))
    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 5
    assert small_batches == [2, 2, 1]
    assert await _contents() == {"new"}


@pytest.mark.parametrize("mode", MODES)
async def test_the_batch_cap_leaves_the_rest_for_the_next_sweep(
    db_engine, small_batches: list[int], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 2)
    await _configure(mode)
    await _seed(*(_turn(f"old-{n}", days_ago=10) for n in range(5)), _turn("new", days_ago=0))
    sm = get_memory_sessionmaker()
    assert await enrichment.run_memory_sweep(sm) == 4
    assert len(await _contents()) == 2
    assert await enrichment.run_memory_sweep(sm) == 1
    assert await _contents() == {"new"}


@pytest.mark.parametrize("mode", MODES)
async def test_the_deadline_stops_the_sweep_between_batches(
    db_engine, small_batches: list[int], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    ticks = iter(range(0, 10_000, 100))
    monkeypatch.setattr(enrichment, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_SECONDS", 150.0)
    await _configure(mode)
    await _seed(*(_turn(f"old-{n}", days_ago=10) for n in range(5)), _turn("new", days_ago=0))
    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 2
    assert small_batches == [2]
    assert len(await _contents()) == 4


async def test_an_expired_deadline_starts_no_batch(
    db_engine, small_batches: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_SECONDS", 0.0)
    await _configure("calendar-days")
    await _seed(_turn("old", days_ago=10))
    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 0
    assert small_batches == []
    assert await _contents() == {"old"}


async def test_the_budget_is_shared_across_scopes(
    db_engine, small_batches: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 3)
    await _configure("active-days")
    await _seed(
        *(_turn(f"a-{n}", days_ago=10, project="/a") for n in range(3)),
        *(_turn(f"b-{n}", days_ago=10, project="/b") for n in range(3)),
        _turn("a-new", days_ago=0, project="/a"),
        _turn("b-new", days_ago=0, project="/b"),
    )
    sm = get_memory_sessionmaker()
    assert await enrichment.run_memory_sweep(sm) == 5
    assert small_batches == [2, 1, 2]
    assert await enrichment.run_memory_sweep(sm) == 1
    assert await _contents() == {"a-new", "b-new"}


async def test_a_scope_with_nothing_expired_costs_one_batch(
    db_engine, small_batches: list[int]
) -> None:
    await _configure("active-days")
    await _seed(_turn("a-old", days_ago=10, project="/a"), _turn("a-new", days_ago=0, project="/a"))
    await _seed(_turn("b-new", days_ago=0, project="/b"))
    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 1
    assert small_batches == [1]


@pytest.mark.parametrize("mode", MODES)
async def test_every_batch_restamps_the_worker_heartbeat(
    db_engine, small_batches: list[int], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    stamped: list[str] = []
    monkeypatch.setattr(enrichment, "touch_heartbeat", stamped.append)
    await _configure(mode)
    await _seed(*(_turn(f"old-{n}", days_ago=10) for n in range(3)), _turn("new", days_ago=0))
    await enrichment.run_memory_sweep(get_memory_sessionmaker())
    assert stamped == [enrichment._WORKER_NAME] * len(small_batches)
    assert len(stamped) == 2


async def test_a_batch_deletes_the_children_of_its_own_rows_only(db_engine) -> None:
    old_ids = await _seed(_turn("old-1", days_ago=10), _turn("old-2", days_ago=10))
    (kept_id,) = await _seed(_turn("new", days_ago=0))
    async with get_memory_sessionmaker()() as session:
        for memory_id in (*old_ids, kept_id):
            session.add(MemoryConcept(memoryId=memory_id, userId="a", concept="c"))
            session.add(SessionMemoryChunk(memoryId=memory_id, chunkIndex=0, text="t", userId="a"))
        await session.commit()
    async with get_memory_sessionmaker()() as session:
        deleted = await session_memory.delete_old(session, _stamp(5), limit=1)
        await session.commit()
    assert deleted == 1
    assert await _count(SessionMemory) == 2
    assert await _count(MemoryConcept) == 2
    assert await _count(SessionMemoryChunk) == 2
    async with get_memory_sessionmaker()() as session:
        left = set(await session.scalars(select(MemoryConcept.memoryId)))
    assert kept_id in left
    assert len(left & set(old_ids)) == 1


@pytest.mark.parametrize("mode", MODES)
async def test_the_sweep_deletes_the_entity_mentions_of_expired_memories(
    db_engine, mode: str
) -> None:
    await _configure(mode)
    old_ids = await _seed(_turn("old-1", days_ago=10), _turn("old-2", days_ago=10))
    (kept_id,) = await _seed(_turn("new", days_ago=0))
    async with get_memory_sessionmaker()() as session:
        session.add_all(
            MemoryEntityMention(entityId=entity, memoryId=memory_id, userId="a")
            for entity, memory_id in enumerate((*old_ids, kept_id), start=1)
        )
        await session.commit()
    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 2
    async with get_memory_sessionmaker()() as session:
        assert list(await session.scalars(select(MemoryEntityMention.memoryId))) == [kept_id]


def after_the_id_read(session: AsyncSession, action: Callable[[], Awaitable[None]]) -> None:
    """Run *action* once, right after the next ``session.scalars`` call returns.

    The batch delete reads its ids with that call, so *action* lands between the read and the
    delete, the way a concurrent recall or a hold change does.
    """
    original = session.scalars

    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        del session.scalars
        result = await original(*args, **kwargs)
        await action()
        return result

    session.scalars = wrapper  # type: ignore[method-assign]


def _call_delete(name: str, session: AsyncSession) -> Awaitable[int]:
    cutoff = _stamp(5)
    if name == "delete_old":
        return session_memory.delete_old(session, cutoff, limit=10, grace_cutoff_iso=cutoff)
    return session_memory.delete_expired_in_scope(
        session, user_id="a", project="/p", cutoff_iso=cutoff, limit=10, grace_cutoff_iso=cutoff
    )


@pytest.mark.parametrize("name", ["delete_old", "delete_expired_in_scope"])
@pytest.mark.parametrize("protection", ["recall", "hold"])
async def test_a_memory_protected_after_the_read_survives_with_its_children(
    db_engine, monkeypatch: pytest.MonkeyPatch, name: str, protection: str
) -> None:
    if protection == "hold":
        extension = MemoryExtension(
            retention_hold=lambda: SessionMemory.consolidatedAt.is_not(None)
        )
        monkeypatch.delenv(extensions.ENV_VAR, raising=False)
        monkeypatch.setattr(extensions, "_registered", [extension])
    protected_id, doomed_id = await _seed(
        _turn("protected", days_ago=10), _turn("doomed", days_ago=10)
    )
    async with get_memory_sessionmaker()() as session:
        for memory_id in (protected_id, doomed_id):
            session.add(MemoryConcept(memoryId=memory_id, userId="a", concept="c"))
            session.add(SessionMemoryChunk(memoryId=memory_id, chunkIndex=0, text="t", userId="a"))
            session.add(MemoryEntityMention(entityId=memory_id, memoryId=memory_id, userId="a"))
        await session.commit()

    async with get_memory_sessionmaker()() as session:

        async def protect() -> None:
            column = "lastAccessedAt" if protection == "recall" else "consolidatedAt"
            stmt = update(SessionMemory).where(SessionMemory.id == protected_id)
            await session.execute(stmt.values({column: _stamp(0)}))

        after_the_id_read(session, protect)
        assert await _call_delete(name, session) == 1
        await session.commit()

    assert await _contents() == {"protected"}
    for model in (MemoryConcept, SessionMemoryChunk, MemoryEntityMention):
        async with get_memory_sessionmaker()() as session:
            assert list(await session.scalars(select(model.memoryId))) == [protected_id]


async def test_the_batch_functions_require_a_limit(db_engine) -> None:
    async with get_memory_sessionmaker()() as session:
        with pytest.raises(TypeError, match="limit"):
            await session_memory.delete_old(session, _stamp(5))  # type: ignore[call-arg]
        with pytest.raises(TypeError, match="limit"):
            await session_memory.delete_expired_in_scope(  # type: ignore[call-arg]
                session, user_id="a", project="/p", cutoff_iso=_stamp(5)
            )
