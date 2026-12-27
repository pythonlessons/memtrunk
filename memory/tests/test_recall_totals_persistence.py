"""The recall totals survive a restart: batched flush, reload, failure and shutdown rules.

A restart is simulated with ``recall_totals.reset_for_testing()``, which drops the counts of the
process and leaves the database as it is. A second worker is simulated the same way, because the
state of one process is module-global.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.admin import reads
from memtrunk_memory.api import MemoryActor, memory_admin_call
from memtrunk_memory.observability import recall_metrics, recall_totals
from memtrunk_memory.repositories import purge, recall_total
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import MemoryRecallTotal
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker


@pytest.fixture(autouse=True)
def _plain_knobs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(knob_store, "knob_snapshot", dict)


def _count(user_id: str = "u1", *, recalls: int = 0, misses: int = 0) -> None:
    for _ in range(recalls):
        recall_totals.count_recall(user_id)
    for _ in range(misses):
        recall_totals.count_probable_miss(user_id)


async def _stored(user_id: str = "u1") -> MemoryRecallTotal | None:
    async with get_memory_sessionmaker()() as session:
        return await recall_total.get_totals(session, user_id)


async def _snapshot(user_id: str = "u1") -> dict[str, Any]:
    return recall_metrics.recall_metrics_snapshot(user_id=user_id, persisted=await _stored(user_id))


async def test_a_flush_writes_the_counts_and_clears_the_delta(db_engine) -> None:
    _count(recalls=5, misses=2)
    await recall_totals.flush_totals(get_memory_sessionmaker())

    row = await _stored()
    assert row is not None
    assert (row.totalRecalls, row.totalProbableMisses) == (5, 2)
    assert not recall_totals._pending
    assert not recall_totals._in_flight


async def test_a_second_flush_adds_to_the_stored_totals_and_keeps_the_first_start_time(
    db_engine,
) -> None:
    sm = get_memory_sessionmaker()
    _count(recalls=3, misses=1)
    await recall_totals.flush_totals(sm)
    first = await _stored()
    assert first is not None
    started = first.since
    _count(recalls=4, misses=2)
    await recall_totals.flush_totals(sm)

    row = await _stored()
    assert row is not None
    assert (row.totalRecalls, row.totalProbableMisses, row.since) == (7, 3, started)


async def test_a_flush_with_nothing_pending_writes_nothing(db_engine) -> None:
    await recall_totals.flush_totals(get_memory_sessionmaker())
    async with get_memory_sessionmaker()() as session:
        assert (await session.scalars(select(MemoryRecallTotal))).all() == []


async def test_the_totals_survive_a_restart(db_engine) -> None:
    sm = get_memory_sessionmaker()
    _count(recalls=10, misses=3)
    await recall_totals.flush_totals(sm)
    first_start = (await _snapshot())["totalsSince"]

    recall_totals.reset_for_testing()
    assert (await _snapshot())["totalRecalls"] == 10

    _count(recalls=2, misses=1)
    snap = await _snapshot()
    assert (snap["totalRecalls"], snap["totalProbableMisses"]) == (12, 4)
    assert snap["totalsSince"] == first_start


async def test_a_read_adds_the_unflushed_delta_to_the_stored_value_once(db_engine) -> None:
    sm = get_memory_sessionmaker()
    _count(recalls=5)
    await recall_totals.flush_totals(sm)
    _count(recalls=2)

    assert (await _snapshot())["totalRecalls"] == 7
    await recall_totals.flush_totals(sm)
    assert (await _snapshot())["totalRecalls"] == 7


async def test_two_processes_add_their_counts_and_lose_none(db_engine_concurrent) -> None:
    sm = get_memory_sessionmaker()
    _count(recalls=4, misses=1)
    await recall_totals.flush_totals(sm)
    recall_totals.reset_for_testing()
    _count(recalls=6, misses=2)
    await recall_totals.flush_totals(sm)

    row = await _stored()
    assert row is not None
    assert (row.totalRecalls, row.totalProbableMisses) == (10, 3)


async def test_concurrent_upserts_of_one_user_lose_no_count(db_engine_concurrent) -> None:
    sm = get_memory_sessionmaker()

    async def write(recalls: int) -> None:
        async with sm() as session:
            await recall_total.add_totals(session, [("u1", recalls, 1, "2026-01-01T00:00:00Z")])
            await session.commit()

    await asyncio.gather(*(write(n) for n in range(1, 21)))

    row = await _stored()
    assert row is not None
    assert (row.totalRecalls, row.totalProbableMisses) == (sum(range(1, 21)), 20)


async def test_the_first_writer_sets_the_start_time_and_a_later_one_never_moves_it(
    db_engine,
) -> None:
    async with get_memory_sessionmaker()() as session:
        await recall_total.add_totals(session, [("u1", 1, 0, "2026-01-01T00:00:00Z")])
        await recall_total.add_totals(session, [("u1", 1, 0, "2026-06-01T00:00:00Z")])
        await session.commit()

    row = await _stored()
    assert row is not None
    assert (row.totalRecalls, row.since) == (2, "2026-01-01T00:00:00Z")


async def test_a_batch_writes_every_user_in_one_flush(db_engine) -> None:
    _count("u1", recalls=1)
    _count("u2", recalls=2, misses=1)
    await recall_totals.flush_totals(get_memory_sessionmaker())

    first, second = await _stored("u1"), await _stored("u2")
    assert first is not None and second is not None
    assert (first.totalRecalls, second.totalRecalls, second.totalProbableMisses) == (1, 2, 1)


async def test_counting_never_touches_the_database(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recall_total, "add_totals", AsyncMock(side_effect=AssertionError))
    monkeypatch.setattr(recall_total, "get_totals", AsyncMock(side_effect=AssertionError))
    for turn in range(200):
        recall_metrics.record_recall(
            user_id="u1", duration_ms=1.0, rows=1, injected_chars=1, project=None
        )
        recall_metrics.note_recall_for_miss_detection(
            user_id="u1", project=None, query=f"query {turn}", result_ids=[turn]
        )
    assert recall_metrics.recall_metrics_snapshot(user_id="u1")["totalRecalls"] == 200
    recall_total.add_totals.assert_not_called()  # type: ignore[attr-defined]


async def test_a_failed_flush_keeps_its_counts_for_the_next_flush(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = get_memory_sessionmaker()
    _count(recalls=5, misses=2)
    real = recall_total.add_totals
    monkeypatch.setattr(recall_total, "add_totals", AsyncMock(side_effect=RuntimeError("down")))
    await recall_totals.flush_totals(sm)

    assert await _stored() is None
    assert (await _snapshot())["totalRecalls"] == 5
    monkeypatch.setattr(recall_total, "add_totals", real)
    _count(recalls=1)
    await recall_totals.flush_totals(sm)

    row = await _stored()
    assert row is not None
    assert (row.totalRecalls, row.totalProbableMisses) == (6, 2)


async def test_a_failed_flush_keeps_the_oldest_start_time(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _count(recalls=1)
    started = recall_totals._pending["u1"].since
    monkeypatch.setattr(recall_total, "add_totals", AsyncMock(side_effect=RuntimeError("down")))
    await recall_totals.flush_totals(get_memory_sessionmaker())

    assert recall_totals._pending["u1"].since == started


async def test_a_cancelled_flush_keeps_its_counts(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _count(recalls=3)
    monkeypatch.setattr(recall_total, "add_totals", AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        await recall_totals.flush_totals(get_memory_sessionmaker())

    assert recall_totals._pending["u1"].recalls == 3
    assert not recall_totals._in_flight


async def test_a_count_that_arrives_during_a_flush_waits_for_the_next_flush(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = get_memory_sessionmaker()
    real = recall_total.add_totals

    async def count_while_writing(session: Any, rows: Any) -> None:
        _count(recalls=1)
        await real(session, rows)

    _count(recalls=5)
    monkeypatch.setattr(recall_total, "add_totals", count_while_writing)
    await recall_totals.flush_totals(sm)

    row = await _stored()
    assert row is not None
    assert row.totalRecalls == 5
    assert recall_totals._pending["u1"].recalls == 1
    assert (await _snapshot())["totalRecalls"] == 6


async def test_a_flush_that_starts_during_another_flush_does_nothing(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = get_memory_sessionmaker()
    real = recall_total.add_totals
    inner: list[None] = []

    async def flush_again(session: Any, rows: Any) -> None:
        inner.append(await recall_totals.flush_totals(sm))
        await real(session, rows)

    _count(recalls=5)
    monkeypatch.setattr(recall_total, "add_totals", flush_again)
    await recall_totals.flush_totals(sm)

    row = await _stored()
    assert row is not None
    assert (row.totalRecalls, inner) == (5, [None])


async def test_the_in_flight_delta_is_forgotten_before_the_session_closes(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[bool, int]] = []
    real_close = AsyncSession.close
    committed = MemoryRecallTotal(
        userId="u1", totalRecalls=5, totalProbableMisses=0, since="s", updatedAt="n"
    )

    async def close_and_record(self: AsyncSession) -> None:
        if not seen:
            seen.append(
                (
                    bool(recall_totals._in_flight),
                    recall_totals.totals("u1", committed)["totalRecalls"],
                )
            )
        await real_close(self)

    _count(recalls=5)
    monkeypatch.setattr(AsyncSession, "close", close_and_record)
    await recall_totals.flush_totals(get_memory_sessionmaker())

    assert seen == [(False, 5)]


async def test_a_failure_after_the_commit_does_not_return_the_written_counts(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_close = AsyncSession.close

    async def close_then_fail(self: AsyncSession) -> None:
        await real_close(self)
        raise RuntimeError("close failed")

    _count(recalls=5)
    monkeypatch.setattr(AsyncSession, "close", close_then_fail)
    await recall_totals.flush_totals(get_memory_sessionmaker())
    monkeypatch.setattr(AsyncSession, "close", real_close)

    row = await _stored()
    assert row is not None
    assert row.totalRecalls == 5
    assert not recall_totals._pending
    assert not recall_totals._in_flight


async def test_reset_for_testing_cancels_a_leaked_loop_so_a_later_start_works(db_engine) -> None:
    sm = get_memory_sessionmaker()
    recall_totals.start_flush(sm)
    leaked = recall_totals._flush_task
    assert leaked is not None

    recall_totals.reset_for_testing()
    await asyncio.sleep(0)

    assert leaked.cancelled()
    assert (recall_totals._flush_task, recall_totals._flush_stop, recall_totals._flush_sm) == (
        None,
        None,
        None,
    )
    recall_totals.start_flush(sm)
    assert recall_totals._flush_task is not None
    assert recall_totals._flush_task is not leaked
    await recall_totals.stop_flush()


async def test_the_loop_flushes_on_its_interval_and_stop_writes_the_rest(
    install_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The test reads while the loop writes, so each session needs its own connection.
    real = recall_total.add_totals
    between: list[int | None] = []
    hook_calls: list[None] = []

    async def read_before_commit(session: Any, rows: Any) -> None:
        hook_calls.append(None)
        await real(session, rows)
        row = await _stored()
        between.append(row.totalRecalls if row else None)

    monkeypatch.setattr(recall_total, "add_totals", read_before_commit)
    monkeypatch.setattr(recall_totals, "_FLUSH_INTERVAL_SEC", 0.01)
    recall_totals.start_flush(get_memory_sessionmaker())
    try:
        _count(recalls=2)
        for _ in range(200):
            if await _stored():
                break
            await asyncio.sleep(0.01)
        assert (stored := await _stored()) is not None and stored.totalRecalls == 2
    finally:
        monkeypatch.setattr(recall_totals, "_FLUSH_INTERVAL_SEC", 3600.0)
        # A short wait can still run. Count only after the loop starts its long wait.
        stop = recall_totals._flush_stop
        assert stop is not None
        long_wait, real_wait = asyncio.Event(), stop.wait

        def start_long_wait() -> Any:
            long_wait.set()
            return real_wait()

        monkeypatch.setattr(stop, "wait", start_long_wait)
        await asyncio.wait_for(long_wait.wait(), 5)
        _count(recalls=3)
        await recall_totals.stop_flush()

    row = await _stored()
    assert row is not None
    assert row.totalRecalls == 5
    assert recall_totals._flush_task is None
    # One read for each write ran before its commit, so it saw only the earlier commits.
    assert between == [None, 2]
    # The flush retries a failed write, so count the calls to catch a failed read.
    assert len(hook_calls) == len(between) == 2


async def test_stop_without_start_is_a_no_op_and_a_second_start_is_ignored(db_engine) -> None:
    await recall_totals.stop_flush()
    sm = get_memory_sessionmaker()
    recall_totals.start_flush(sm)
    task = recall_totals._flush_task
    recall_totals.start_flush(sm)
    assert recall_totals._flush_task is task
    await recall_totals.stop_flush()
    assert recall_totals._flush_task is None


async def test_the_user_purge_erases_the_totals_row(db_engine) -> None:
    sm = get_memory_sessionmaker()
    _count("u1", recalls=1)
    _count("u2", recalls=1)
    await recall_totals.flush_totals(sm)

    await purge.purge_user(sm, "u1")

    assert await _stored("u1") is None
    assert await _stored("u2") is not None


_ACTOR = MemoryActor(
    user_id="admin-1",
    role="master_admin",
    auth_enabled=True,
    can_read_all=True,
    is_master_admin=True,
    read_only=False,
    impersonating=False,
)
_BODY = {"deepEnabledProjects": [], "deepDisabledProjects": []}


async def _overview() -> dict[str, Any]:
    return (await memory_admin_call("reads.overview", _ACTOR, body=_BODY)).body


async def test_the_overview_adds_the_unflushed_delta_to_the_stored_totals(db_engine) -> None:
    _count("admin-1", recalls=8, misses=2)
    await recall_totals.flush_totals(get_memory_sessionmaker())
    recall_totals.reset_for_testing()
    _count("admin-1", recalls=1)

    body = await _overview()

    metrics = body["recallMetrics"]
    assert (metrics["totalRecalls"], metrics["totalProbableMisses"]) == (9, 2)
    assert metrics["totalsSince"] is not None
    assert body["degraded"] is False


async def test_a_failing_totals_read_degrades_the_overview_and_keeps_the_process_counts(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _count("admin-1", recalls=3)
    monkeypatch.setattr(reads, "_recall_totals_view", AsyncMock(side_effect=RuntimeError("down")))

    body = await _overview()

    assert body["degraded"] is True
    assert body["recallMetrics"]["totalRecalls"] == 3
