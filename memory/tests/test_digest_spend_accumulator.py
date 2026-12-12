"""The digest spend buffer: charges add to an in-process total, a loop flushes it, and the cap
reads (`get_daily_cost`, the guard of `reserve_daily_cost`) count the buffered total."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import sqlalchemy as sa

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
