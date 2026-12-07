"""A user purge removes the injection signals of that user and no other user's, and strands none.

A signal row has no owner column, so the purge reaches it through the injection events of the
owner and must drain it before those events.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from memtrunk_memory.repositories import purge
from memtrunk_memory.shared.models import MemoryInjectionEvent, MemoryInjectionSignal
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

_TS = "2026-01-01T00:00:00.000Z"
_SIGNALS_PER_EVENT = 2


async def _seed() -> None:
    async with get_memory_sessionmaker()() as session:
        for event_id, user in ((1, "a"), (2, "a"), (3, "b")):
            session.add(MemoryInjectionEvent(id=event_id, ts=_TS, userId=user, outcome="injected"))
            session.add_all(
                MemoryInjectionSignal(
                    eventId=event_id, memoryId=event_id * 10 + n, attributed=False, method="none"
                )
                for n in range(_SIGNALS_PER_EVENT)
            )
        await session.commit()


async def _signal_event_ids() -> list[int]:
    async with get_memory_sessionmaker()() as session:
        return sorted(await session.scalars(select(MemoryInjectionSignal.eventId)))


async def _event_ids() -> list[int]:
    async with get_memory_sessionmaker()() as session:
        return sorted(await session.scalars(select(MemoryInjectionEvent.id)))


def test_the_signal_table_is_in_the_purge_inventory_before_the_event_table() -> None:
    tables = list(purge.PURGE_TABLES)
    assert tables.index("memory_injection_signal") < tables.index("memory_injection_event")


async def test_the_preview_counts_only_the_signals_of_the_user(db_engine) -> None:
    await _seed()
    sm = get_memory_sessionmaker()
    assert (await purge.count_by_user(sm, "a"))["memory_injection_signal"] == 4
    assert (await purge.count_by_user(sm, "b"))["memory_injection_signal"] == 2
    assert (await purge.count_by_user(sm, "nobody"))["memory_injection_signal"] == 0


@pytest.mark.parametrize("batch", [1, 3, 1000])
async def test_a_purge_removes_the_signals_of_one_user_and_keeps_the_other(
    db_engine, batch: int
) -> None:
    await _seed()
    sm = get_memory_sessionmaker()
    deleted = await purge.delete_by_user(sm, "a", batch=batch)
    assert deleted["memory_injection_signal"] == 4
    assert deleted["memory_injection_event"] == 2
    assert await _signal_event_ids() == [3, 3]
    assert await _event_ids() == [3]


async def test_a_purge_leaves_no_signal_without_its_event(db_engine) -> None:
    await _seed()
    await purge.delete_by_user(get_memory_sessionmaker(), "a")
    assert set(await _signal_event_ids()) <= set(await _event_ids())


async def test_the_report_after_a_purge_counts_no_signal_left_for_the_user(db_engine) -> None:
    await _seed()
    report = await purge.purge_user(get_memory_sessionmaker(), "a")
    assert report.failed_table is None
    assert report.deleted["memory_injection_signal"] == 4
    assert report.remaining is not None
    assert report.remaining["memory_injection_signal"] == 0


async def test_a_dry_run_deletes_nothing(db_engine) -> None:
    await _seed()
    report = await purge.purge_user(get_memory_sessionmaker(), "a", dry_run=True)
    assert report.deleted["memory_injection_signal"] == 4
    assert len(await _signal_event_ids()) == 6
