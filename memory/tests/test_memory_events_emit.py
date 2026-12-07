"""The return contract of ``emit_memory_event``: True when the event is recorded or already
waiting, False when the write failed, and never an exception."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from memtrunk_memory.repositories import events
from memtrunk_memory.shared.models import MemoryEvent
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

KEY = "embedder_unhealthy:host:1"


async def _emit(sm: Any, key: str = KEY) -> bool:
    return await events.emit_memory_event(
        sm,
        kind="embedder_unhealthy",
        severity="warning",
        audience="admins",
        title="t",
        message="m",
        dedupe_key=key,
    )


async def _stored_ids() -> list[int]:
    async with get_memory_sessionmaker()() as session:
        return list(await session.scalars(select(MemoryEvent.id).order_by(MemoryEvent.id)))


def _broken_sessionmaker() -> None:
    raise RuntimeError("outbox down")


async def test_a_recorded_event_returns_true(db_engine) -> None:
    assert await _emit(get_memory_sessionmaker()) is True
    assert len(await _stored_ids()) == 1


async def test_a_duplicate_of_an_unacked_event_returns_true_and_adds_no_row(db_engine) -> None:
    sm = get_memory_sessionmaker()
    assert await _emit(sm) is True
    assert await _emit(sm) is True
    assert len(await _stored_ids()) == 1


async def test_the_same_key_after_an_ack_is_recorded_again_and_returns_true(db_engine) -> None:
    sm = get_memory_sessionmaker()
    assert await _emit(sm) is True
    [first] = await _stored_ids()
    assert await events.ack(sm, [first]) == 1
    assert await _emit(sm) is True
    ids = await _stored_ids()
    assert len(ids) == 2 and ids[0] == first


async def test_another_key_is_a_new_event(db_engine) -> None:
    sm = get_memory_sessionmaker()
    assert await _emit(sm) is True
    assert await _emit(sm, "embedder_unhealthy:host:2") is True
    assert len(await _stored_ids()) == 2


async def test_a_failed_write_returns_false_and_never_raises(db_engine) -> None:
    assert await _emit(_broken_sessionmaker) is False
    assert await _stored_ids() == []
