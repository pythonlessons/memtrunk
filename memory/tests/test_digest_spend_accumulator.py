"""The digest spend buffer: charges add to an in-process total, a loop flushes it, and the cap
reads (`get_daily_cost`, the guard of `reserve_daily_cost`) count the buffered total."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.repositories import attempt_fence, digest_spend
from memtrunk_memory.shared.models import DigestSpendDaily
from tests.attempt_fence_support import DAY, FAMILY, USER, claim_kwargs

FAMILY_BUCKET = f"{DAY}#{FAMILY}"


@pytest.fixture(autouse=True)
async def _buffering_off():
    yield
    digest_spend._pending.clear()
    await digest_spend.stop_buffering()


async def _charge(db, cost: float, *, day: str = DAY, user_id: str = USER, **kwargs: Any) -> None:
    await digest_spend.add_daily_cost(
        db.sm, user_id=user_id, bucket_day=day, cost_usd=cost, **kwargs
    )


async def _stored(db, day: str = DAY, user_id: str = USER) -> tuple[float, int] | None:
    async with db.sm() as session:
        row = (
            await session.execute(
                sa.select(DigestSpendDaily.costUsd, DigestSpendDaily.digestCount).where(
                    DigestSpendDaily.userId == user_id, DigestSpendDaily.bucketDay == day
                )
            )
        ).first()
    return None if row is None else (row.costUsd, row.digestCount)


async def _reserve(db, amount: float, limit: float, *, day: str = DAY) -> bool:
    async with db.sm() as session, session.begin():
        return await digest_spend.reserve_daily_cost(
            session, user_id=USER, bucket_day=day, amount_usd=amount, limit_usd=limit
        )


async def _cost(db, day: str = DAY) -> float:
    return await digest_spend.get_daily_cost(db.sm, user_id=USER, bucket_day=day)


def _stop_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(digest_spend, "_FLUSH_INTERVAL_SEC", 3600.0)


async def test_without_buffering_a_charge_writes_through(fence_db):
    await _charge(fence_db, 0.5)
    await _charge(fence_db, 0.25)
    assert await _stored(fence_db) == (0.75, 2)
    assert digest_spend._pending == {}


async def test_a_buffered_charge_touches_neither_the_database_nor_the_session(
    fence_db, monkeypatch
):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)

    class _ForbiddenSession:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError("a buffered charge must not use the session")

    await _charge(fence_db, 0.5, session=_ForbiddenSession())
    await _charge(fence_db, 0.25)
    assert await _stored(fence_db) is None
    assert digest_spend._pending == {(USER, DAY): (0.75, 2)}


async def test_the_daily_cost_counts_the_buffered_and_the_stored_spend(fence_db, monkeypatch):
    await _charge(fence_db, 1.0)
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.5)
    await _charge(fence_db, 0.125, day="2026-03-02")
    assert await _cost(fence_db) == 1.5
    assert await _cost(fence_db, "2026-03-02") == 0.125
    async with fence_db.sm() as session:
        assert (
            await digest_spend.get_daily_cost(
                fence_db.sm, user_id=USER, bucket_day=DAY, session=session
            )
            == 1.5
        )


async def test_a_flush_writes_every_bucket_once_and_empties_the_buffer(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    for cost in (0.5, 0.25, 0.25):
        await _charge(fence_db, cost)
    await _charge(fence_db, 2.0, day="2026-03-02")
    await digest_spend.flush_pending(fence_db.sm)
    assert await _stored(fence_db) == (1.0, 3)
    assert await _stored(fence_db, "2026-03-02") == (2.0, 1)
    assert digest_spend._pending == {}
    assert await _cost(fence_db) == 1.0


async def test_the_flush_loop_writes_on_its_interval(fence_db, monkeypatch):
    monkeypatch.setattr(digest_spend, "_FLUSH_INTERVAL_SEC", 0.02)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.5)
    for _ in range(200):
        if await _stored(fence_db) is not None:
            break
        await asyncio.sleep(0.02)
    assert await _stored(fence_db) == (0.5, 1)


async def test_a_failed_flush_keeps_the_spend_for_the_next_flush(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.5)
    real = digest_spend._upsert

    async def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("lock timeout")

    monkeypatch.setattr(digest_spend, "_upsert", broken)
    await digest_spend.flush_pending(fence_db.sm)
    assert await _stored(fence_db) is None
    assert digest_spend._pending == {(USER, DAY): (0.5, 1)}
    assert await _cost(fence_db) == 0.5
    monkeypatch.setattr(digest_spend, "_upsert", real)
    await digest_spend.flush_pending(fence_db.sm)
    assert await _stored(fence_db) == (0.5, 1)
    assert digest_spend._pending == {}


async def test_a_charge_that_lands_during_a_flush_write_stays_buffered(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.5)
    real = digest_spend._upsert

    async def charge_then_write(*args: Any, **kwargs: Any) -> None:
        await real(*args, **kwargs)
        await _charge(fence_db, 0.25)

    monkeypatch.setattr(digest_spend, "_upsert", charge_then_write)
    await digest_spend.flush_pending(fence_db.sm)
    monkeypatch.setattr(digest_spend, "_upsert", real)
    assert await _stored(fence_db) == (0.5, 1)
    assert digest_spend._pending == {(USER, DAY): (0.25, 1)}
    assert await _cost(fence_db) == 0.75


async def test_stop_flushes_and_returns_to_write_through(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.5)
    await digest_spend.stop_buffering()
    assert await _stored(fence_db) == (0.5, 1)
    assert digest_spend._buffering is False
    await _charge(fence_db, 0.25)
    assert await _stored(fence_db) == (0.75, 2)
    assert digest_spend._pending == {}


async def test_stop_without_start_is_a_no_op(fence_db):
    await digest_spend.stop_buffering()
    assert digest_spend._buffering is False


async def test_a_second_start_keeps_the_first_loop(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    task = digest_spend._flush_task
    digest_spend.start_buffering(fence_db.sm)
    assert digest_spend._flush_task is task


async def test_spend_that_the_final_flush_cannot_write_is_discarded(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.5)

    async def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("database gone")

    monkeypatch.setattr(digest_spend, "_upsert", broken)
    await digest_spend.stop_buffering()
    assert digest_spend._pending == {}
    assert digest_spend._flush_task is None and digest_spend._buffering is False


async def test_a_buffered_charge_makes_the_reserve_refuse_at_the_cap(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.75)
    assert await _reserve(fence_db, 0.5, 1.0) is False
    assert await _stored(fence_db) is None
    assert await _reserve(fence_db, 0.25, 1.0) is True
    assert await _stored(fence_db) == (0.25, 1)


async def test_the_buffered_charge_and_the_stored_row_add_up_in_the_reserve_guard(
    fence_db, monkeypatch
):
    assert await _reserve(fence_db, 0.5, 1.0) is True
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.25)
    assert await _reserve(fence_db, 0.5, 1.0) is False
    assert await _reserve(fence_db, 0.25, 1.0) is True
    assert await _stored(fence_db) == (0.75, 2)


async def test_the_reserve_guard_without_a_buffer_is_unchanged(fence_db):
    assert await _reserve(fence_db, 0.75, 1.0) is True
    assert await _reserve(fence_db, 0.5, 1.0) is False
    assert await _reserve(fence_db, 0.25, 1.0) is True
    assert await _stored(fence_db) == (1.0, 2)


async def test_a_buffer_over_the_limit_refuses_every_reserve(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 2.0)
    assert await _reserve(fence_db, 0.0, 1.0) is False
    assert await _stored(fence_db) is None


async def test_a_flush_then_a_reserve_stays_consistent(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.5)
    assert await _reserve(fence_db, 0.25, 1.0) is True
    await digest_spend.flush_pending(fence_db.sm)
    assert digest_spend._pending == {}
    assert await _stored(fence_db) == (0.75, 2)
    assert await _reserve(fence_db, 0.5, 1.0) is False
    assert await _reserve(fence_db, 0.25, 1.0) is True
    assert await _stored(fence_db) == (1.0, 3)


async def test_a_settle_after_a_flush_finds_its_bucket_rows(fence_db, clock, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    result = await attempt_fence.claim(fence_db.sm, **claim_kwargs("s"))
    assert result.status == "claimed"
    await _charge(fence_db, 0.5)
    await _charge(fence_db, 0.5, day=FAMILY_BUCKET)
    await digest_spend.flush_pending(fence_db.sm)
    async with fence_db.sm() as session, session.begin():
        settled = await attempt_fence.settle(
            session, result.claim, status="settled", charge_usd=0.1, cost_known=True
        )
    assert settled is True
    assert await _stored(fence_db) == (pytest.approx(0.6), 2)
    assert await _stored(fence_db, FAMILY_BUCKET) == (pytest.approx(0.6), 2)


async def test_a_settle_does_not_need_the_buffer_to_be_flushed(fence_db, clock, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    result = await attempt_fence.claim(fence_db.sm, **claim_kwargs("s"))
    await _charge(fence_db, 0.5)
    async with fence_db.sm() as session, session.begin():
        assert await attempt_fence.settle(
            session, result.claim, status="settled", charge_usd=0.1, cost_known=True
        )
    assert await _stored(fence_db) == (pytest.approx(0.1), 1)
    assert digest_spend._pending == {(USER, DAY): (0.5, 1)}
    assert await _cost(fence_db) == pytest.approx(0.6)


async def test_the_cap_holds_under_concurrent_buffered_charges_and_reserves(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.5)
    limit = 2.0

    async def charger() -> None:
        for _ in range(4):
            await _charge(fence_db, 0.125)
            await asyncio.sleep(0)

    async def reserver() -> bool:
        await asyncio.sleep(0)
        return await _reserve(fence_db, 0.25, limit)

    async def flusher() -> None:
        for _ in range(3):
            await digest_spend.flush_pending(fence_db.sm)
            await asyncio.sleep(0)

    results = await asyncio.gather(
        *(charger() for _ in range(2)), *(reserver() for _ in range(12)), flusher()
    )
    await digest_spend.flush_pending(fence_db.sm)
    reserved = sum(1 for result in results[2:-1] if result is True)
    assert reserved * 0.25 + 0.5 <= limit
    stored = await _stored(fence_db)
    assert stored is not None
    assert stored[0] == pytest.approx(0.5 + 8 * 0.125 + reserved * 0.25)
    assert stored[1] == 1 + 8 + reserved


async def test_concurrent_reserves_with_a_buffered_charge_never_pass_the_limit(
    fence_db, monkeypatch
):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.5)
    results = await asyncio.gather(*(_reserve(fence_db, 0.25, 1.0) for _ in range(12)))
    assert sorted(results) == [False] * 10 + [True] * 2
    await digest_spend.flush_pending(fence_db.sm)
    assert (await _stored(fence_db))[0] == 1.0


async def test_a_charge_with_a_session_flushes_onto_it_and_the_caller_commits(fence_db):
    async with fence_db.sm() as session:
        await _charge(fence_db, 0.25, session=session)
        await session.commit()
    assert await _stored(fence_db) == (0.25, 1)


async def test_concurrent_charges_are_summed_exactly_on_flush(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    costs = [0.005 * (index % 7 + 1) for index in range(210)]
    await asyncio.gather(
        *(_charge(fence_db, cost, user_id=f"u{index % 3}") for index, cost in enumerate(costs))
    )
    assert await _stored(fence_db, user_id="u0") is None
    await digest_spend.flush_pending(fence_db.sm)
    for user in ("u0", "u1", "u2"):
        mine = [cost for index, cost in enumerate(costs) if f"u{index % 3}" == user]
        stored = await _stored(fence_db, user_id=user)
        assert stored is not None
        assert stored[0] == pytest.approx(sum(mine))
        assert stored[1] == len(mine)


async def test_a_charge_on_a_caller_session_runs_no_statement_on_it(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    session = AsyncMock()
    await _charge(fence_db, 0.4, session=session)
    assert session.mock_calls == []
    await digest_spend.flush_pending(fence_db.sm)
    assert await _stored(fence_db) == (0.4, 1)


async def test_keys_are_flushed_in_sorted_order(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    order: list[tuple[str, str]] = []
    real = digest_spend._upsert

    async def spy(session: AsyncSession, user_id: str, day: str, cost: float, count: int) -> None:
        order.append((user_id, day))
        await real(session, user_id, day, cost, count)

    monkeypatch.setattr(digest_spend, "_upsert", spy)
    digest_spend.start_buffering(fence_db.sm)
    for user, day in (("u2", DAY), ("u1", "2026-03-02"), ("u1", DAY), ("u3", DAY)):
        await _charge(fence_db, 0.1, user_id=user, day=day)
    await digest_spend.flush_pending(fence_db.sm)
    assert order == sorted(order) and len(order) == 4


async def test_a_second_flush_with_nothing_pending_writes_nothing(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.4)
    await digest_spend.flush_pending(fence_db.sm)
    await digest_spend.flush_pending(fence_db.sm)
    assert await _stored(fence_db) == (0.4, 1)


async def test_a_read_parked_across_a_flush_never_reads_below_a_charge_made_before_it(
    fence_db, monkeypatch
):
    _stop_the_loop(monkeypatch)
    parked, release = asyncio.Event(), asyncio.Event()

    class _ParkedAfterSelect:
        def __init__(self, real: AsyncSession) -> None:
            self.real = real

        async def scalar(self, stmt: Any) -> Any:
            value = await self.real.scalar(stmt)
            parked.set()
            await release.wait()
            return value

    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.4)
    async with fence_db.sm() as real:
        reader = asyncio.create_task(
            digest_spend.get_daily_cost(
                fence_db.sm,
                user_id=USER,
                bucket_day=DAY,
                session=_ParkedAfterSelect(real),  # type: ignore[arg-type]
            )
        )
        await parked.wait()
        await digest_spend.flush_pending(fence_db.sm)
        release.set()
        spent = await reader
    assert spent >= 0.4 - 1e-9
    assert await _stored(fence_db) == (0.4, 1)


async def test_one_failing_key_does_not_block_the_others(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    real = digest_spend._upsert

    async def flaky(session: AsyncSession, user_id: str, *args: Any) -> None:
        if user_id == "u1":
            raise RuntimeError("boom")
        await real(session, user_id, *args)

    monkeypatch.setattr(digest_spend, "_upsert", flaky)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.4, user_id="u1")
    await _charge(fence_db, 0.3, user_id="u2")
    await digest_spend.flush_pending(fence_db.sm)
    assert await _stored(fence_db, user_id="u1") is None
    assert await _stored(fence_db, user_id="u2") == (0.3, 1)
    assert digest_spend._pending == {("u1", DAY): (0.4, 1)}


def _park_the_first_commit(monkeypatch: pytest.MonkeyPatch) -> tuple[asyncio.Event, asyncio.Event]:
    real_commit = AsyncSession.commit
    committed, release = asyncio.Event(), asyncio.Event()
    parked_once: list[bool] = []

    async def parking_commit(self: AsyncSession) -> None:
        await real_commit(self)
        if not parked_once:
            parked_once.append(True)
            committed.set()
            await release.wait()

    monkeypatch.setattr(digest_spend, "_FLUSH_INTERVAL_SEC", 0.01)
    monkeypatch.setattr(AsyncSession, "commit", parking_commit)
    return committed, release


async def test_stop_lets_a_flush_that_already_committed_finish_and_writes_it_once(
    fence_db, monkeypatch
):
    committed, release = _park_the_first_commit(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.4)
    await committed.wait()
    stopper = asyncio.create_task(digest_spend.stop_buffering())
    await asyncio.sleep(0.05)
    assert not stopper.done()
    release.set()
    await stopper
    assert await _stored(fence_db) == (0.4, 1)
    assert digest_spend._pending == {}


async def test_a_cancelled_stop_does_not_cancel_a_flush_parked_after_its_commit(
    fence_db, monkeypatch
):
    committed, release = _park_the_first_commit(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    loop_task = digest_spend._flush_task
    assert loop_task is not None
    await _charge(fence_db, 0.4)
    await committed.wait()
    stopper = asyncio.create_task(digest_spend.stop_buffering())
    await asyncio.sleep(0.05)
    stopper.cancel()
    await asyncio.wait({stopper}, timeout=5)
    assert stopper.cancelled()
    assert not loop_task.done()
    release.set()
    await asyncio.wait({loop_task}, timeout=5)
    assert loop_task.done() and not loop_task.cancelled()
    assert await _stored(fence_db) == (0.4, 1)
    assert digest_spend._pending == {}
    assert digest_spend._buffering is False
    await _charge(fence_db, 0.1)
    assert await _stored(fence_db) == (0.5, 2)


async def test_a_start_during_a_stop_does_not_start_a_second_loop(fence_db, monkeypatch):
    committed, release = _park_the_first_commit(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.4)
    await committed.wait()
    stopper = asyncio.create_task(digest_spend.stop_buffering())
    await asyncio.sleep(0.01)
    digest_spend.start_buffering(fence_db.sm)
    await asyncio.sleep(0.05)
    release.set()
    await stopper
    assert await _stored(fence_db) == (0.4, 1)
    assert digest_spend._pending == {}
    assert digest_spend._flush_task is None


async def test_a_second_concurrent_stop_returns_without_a_second_final_flush(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.4)
    await asyncio.gather(digest_spend.stop_buffering(), digest_spend.stop_buffering())
    assert await _stored(fence_db) == (0.4, 1)


async def test_stop_warns_when_the_final_flush_cannot_write_the_spend(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    await _charge(fence_db, 0.5)

    async def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("database gone")

    warnings: list[str] = []
    monkeypatch.setattr(digest_spend, "_upsert", broken)
    monkeypatch.setattr(
        digest_spend.logger, "warn", lambda message, *a, **k: warnings.append(message)
    )
    await digest_spend.stop_buffering()
    assert any("discarded unwritten spend for 1 bucket" in message for message in warnings)
    assert await _cost(fence_db) == 0.0


# --- charging sessions ------------------------------------------------------------------------


async def test_a_charge_on_a_charging_session_waits_for_the_close_and_counts_until_then(fence_db):
    async with digest_spend.charging_session(fence_db.sm) as session:
        await _charge(fence_db, 0.5, session=session)
        await _charge(fence_db, 0.25, session=session)
        assert not session.in_transaction()
        assert await _stored(fence_db) is None
        assert await _cost(fence_db) == 0.75
        assert not await _reserve(fence_db, 0.5, 1.0)
    assert await _stored(fence_db) == (0.75, 2)
    assert await _cost(fence_db) == 0.75
    assert digest_spend._deferred == {}


async def test_a_rollback_of_a_charging_session_keeps_the_charge(fence_db):
    with pytest.raises(LookupError):
        async with digest_spend.charging_session(fence_db.sm) as session, session.begin():
            await _charge(fence_db, 0.5, session=session)
            raise LookupError("the store failed")
    assert await _stored(fence_db) == (0.5, 1)
    assert digest_spend._deferred == {}


async def test_a_charging_session_with_the_buffer_on_charges_the_buffer(fence_db, monkeypatch):
    _stop_the_loop(monkeypatch)
    digest_spend.start_buffering(fence_db.sm)
    async with digest_spend.charging_session(fence_db.sm) as session:
        await _charge(fence_db, 0.5, session=session)
        assert digest_spend._pending == {(USER, DAY): (0.5, 1)}
        assert digest_spend._deferred == {}
    assert await _cost(fence_db) == 0.5


async def test_a_failed_write_of_a_held_charge_keeps_the_error_of_the_body(fence_db, monkeypatch):
    write = AsyncMock(side_effect=OSError("disk"))
    monkeypatch.setattr(digest_spend, "_upsert", write)
    with pytest.raises(LookupError):
        async with digest_spend.charging_session(fence_db.sm) as session:
            await _charge(fence_db, 0.5, session=session)
            await _charge(fence_db, 0.25, session=session)
            raise LookupError("the store failed")
    assert write.await_count == 2
    assert digest_spend._deferred == {}
    assert await _cost(fence_db) == 0.0


def _gated_upsert(monkeypatch) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold each upsert between the two events."""
    entered, release = asyncio.Event(), asyncio.Event()
    real = digest_spend._upsert

    async def upsert(*args: Any) -> None:
        entered.set()
        await release.wait()
        await real(*args)

    monkeypatch.setattr(digest_spend, "_upsert", upsert)
    return entered, release


async def _held_write(fence_db, entered: asyncio.Event) -> asyncio.Task[None]:
    """Start a session that holds two charges, and wait until it writes the first one."""
    running = asyncio.create_task(_two_held_charges(fence_db))
    waiter = asyncio.create_task(entered.wait())
    await asyncio.wait({running, waiter}, return_when=asyncio.FIRST_COMPLETED)
    waiter.cancel()
    assert entered.is_set(), f"the session ended before its write: {running}"
    return running


async def _two_held_charges(fence_db) -> None:
    async with digest_spend.charging_session(fence_db.sm) as session:
        await _charge(fence_db, 0.5, session=session)
        await _charge(fence_db, 0.25, session=session)


async def test_a_cancel_during_the_write_of_held_charges_loses_none(fence_db, monkeypatch):
    entered, release = _gated_upsert(monkeypatch)
    running = await _held_write(fence_db, entered)
    running.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert await _stored(fence_db) == (0.75, 2)
    assert digest_spend._deferred == {}


async def test_a_second_cancel_during_the_write_still_releases_the_held_charges(
    fence_db, monkeypatch
):
    entered, _release = _gated_upsert(monkeypatch)
    running = await _held_write(fence_db, entered)
    for _ in range(2):
        running.cancel()
        await asyncio.sleep(0)
    with pytest.raises(asyncio.CancelledError):
        await running
    assert digest_spend._deferred == {}
    assert await _stored(fence_db) is None


async def test_a_failed_write_does_not_replace_the_cancel_of_its_caller(caplog):
    entered, release = asyncio.Event(), asyncio.Event()

    async def write() -> None:
        entered.set()
        await release.wait()
        raise OSError("disk")

    running = asyncio.create_task(digest_spend.finish_despite_cancel(write()))
    await entered.wait()
    running.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert "OSError" in caplog.text
