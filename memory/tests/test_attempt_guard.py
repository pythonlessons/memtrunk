"""attempt_guard: claim -> upstream call -> settle composition over the durable fence.

Runs on real file databases (both journal modes) with a controllable clock. The single-attempt
composition drives a real ``ApiSummarizer.complete_single_attempt`` through a mock transport.
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import httpx
import pytest
import sqlalchemy as sa

from memtrunk_memory.shared.models import DigestSpendDaily, MemoryAttemptFence
from memtrunk_memory.ingestion.attempt_guard import MIN_COST_USD, guarded_attempt
from memtrunk_memory.ingestion.single_attempt import SummarizerSingleAttemptError
from memtrunk_memory.ingestion.summarizer import ApiSummarizer
from memtrunk_memory.repositories import attempt_fence
from tests.attempt_fence_support import CAP, DAY, FAMILY, SHARE, USER

MODEL = "antigravity/claude-sonnet-4-6"
FAMILY_BUCKET = f"{DAY}#{FAMILY}"


def _guard(db, subject, call, **overrides):
    return guarded_attempt(
        db.sm,
        **{
            "user_id": USER,
            "family": FAMILY,
            "subject_key": subject,
            "max_attempts": 1,
            "request_prices_usd": [0.25],
            "daily_cap_usd": CAP,
            "family_share_pct": SHARE,
            "call": call,
            "candidate_count": 1,
        }
        | overrides,
    )


async def _ok():
    return "report"


async def test_success_settles_at_the_floored_reservation_and_persists_in_the_same_transaction(
    fence_db, clock
):
    written = []

    async def persist(session, value):
        written.append(value)
        row = await attempt_fence.get(session, user_id=USER, family=FAMILY, subject_key="s")
        assert row.status == "settled"
        await session.execute(sa.text("CREATE TABLE IF NOT EXISTS product(v TEXT)"))
        await session.execute(sa.text("INSERT INTO product VALUES (:v)"), {"v": value})

    outcome = await _guard(fence_db, "s", _ok, persist=persist)
    assert (outcome.status, outcome.value, written) == ("completed", "report", ["report"])
    row = await fence_db.fence("s")
    assert (row.status, row.chargedUsd, row.costKnown, row.spentUsd) == (
        "settled",
        0.25,
        False,
        0.25,
    )
    assert await fence_db.bucket(DAY) == 0.25
    async with fence_db.sm() as session:
        assert (await session.execute(sa.text("SELECT v FROM product"))).scalars().all() == [
            "report"
        ]


async def test_the_reservation_is_committed_and_visible_before_the_upstream_call_runs(
    fence_db, clock
):
    seen = {}

    async def call():
        row = await fence_db.fence("s")
        seen.update(status=row.status, bucket=await fence_db.bucket(DAY), attempts=row.attempts)
        return "report"

    await _guard(fence_db, "s", call)
    assert seen == {"status": "started", "bucket": 0.25, "attempts": 1}


async def test_an_exception_after_the_send_settles_unknown_and_keeps_the_reservation(
    fence_db, clock
):
    calls = []

    async def call():
        calls.append(1)
        raise RuntimeError("boom")

    outcome = await _guard(fence_db, "s", call)
    assert outcome.status == "unknown"
    row = await fence_db.fence("s")
    assert (row.status, row.costKnown, row.chargedUsd, row.lastError) == (
        "unknown",
        False,
        0.25,
        "RuntimeError",
    )
    assert await fence_db.bucket(DAY) == 0.25
    assert await fence_db.bucket(FAMILY_BUCKET) == 0.25
    assert (await _guard(fence_db, "s", call)).status == "exhausted"
    assert calls == [1]


async def test_cancellation_during_the_call_settles_unknown_holds_the_reservation_and_reraises(
    fence_db, clock
):
    started = asyncio.Event()

    async def call():
        started.set()
        await asyncio.sleep(3600)

    task = asyncio.ensure_future(_guard(fence_db, "s", call))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    row = await fence_db.fence("s")
    assert (row.status, row.lastError, row.chargedUsd) == ("unknown", "CancelledError", 0.25)
    assert await fence_db.bucket(DAY) == 0.25


async def test_cancellation_during_the_settle_still_lands_the_settle_and_the_product_write(
    fence_db, clock
):
    in_settle = asyncio.Event()
    release = asyncio.Event()
    written = []

    async def persist(session, value):
        in_settle.set()
        await release.wait()
        written.append(value)

    task = asyncio.ensure_future(_guard(fence_db, "s", _ok, persist=persist))
    await in_settle.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (await fence_db.fence("s")).status == "started"

    release.set()
    for _ in range(200):
        if (await fence_db.fence("s")).status != "started":
            break
        await asyncio.sleep(0.05)
    row = await fence_db.fence("s")
    assert (row.status, row.chargedUsd, written) == ("settled", 0.25, ["report"])
    assert await fence_db.bucket(DAY) == 0.25


async def test_a_failed_product_write_rolls_back_with_the_settle_and_holds_the_spend(
    fence_db, clock
):
    async def persist(session, value):
        await session.execute(sa.text("SELECT * FROM no_such_table"))

    outcome = await _guard(fence_db, "s", _ok, persist=persist)
    assert outcome.status == "unknown" and outcome.value is None
    row = await fence_db.fence("s")
    assert (row.status, row.lastError) == ("unknown", "OperationalError")
    assert await fence_db.bucket(DAY) == 0.25
    assert (await _guard(fence_db, "s", _ok)).status == "exhausted"


async def test_a_taken_over_attempt_is_fenced_writes_nothing_and_both_reservations_stay(
    fence_db, clock
):
    persisted = []

    async def persist(session, value):
        persisted.append(value)

    async def call():
        clock.advance(211)
        took = await attempt_fence.claim(
            fence_db.sm,
            user_id=USER,
            family=FAMILY,
            subject_key="s",
            max_attempts=2,
            reservation_usd=0.25,
            daily_cap_usd=CAP,
            family_share_pct=SHARE,
            lease_s=210.0,
        )
        assert took.status == "claimed"
        return "late"

    outcome = await _guard(fence_db, "s", call, persist=persist, max_attempts=2)
    assert outcome.status == "fenced" and persisted == []
    row = await fence_db.fence("s")
    assert (row.status, row.attempts, row.spentUsd) == ("started", 2, 0.0)
    assert await fence_db.bucket(DAY) == 0.5


async def test_failover_chain_must_price_every_candidate_it_may_try(fence_db, clock):
    calls = []

    async def call():
        calls.append(1)

    with pytest.raises(ValueError, match="every candidate"):
        await _guard(fence_db, "s", call, request_prices_usd=[0.25], candidate_count=3)
    assert calls == [] and await fence_db.count(MemoryAttemptFence) == 0

    outcome = await _guard(
        fence_db, "s", call, request_prices_usd=[0.25, 0.5, 0.25], candidate_count=3
    )
    assert outcome.status == "completed"
    assert await fence_db.bucket(DAY) == 1.0
    assert (await fence_db.fence("s")).reservationUsd == 1.0


async def test_candidate_count_is_required_so_a_chain_cannot_silently_default_to_one(
    fence_db, clock
):
    with pytest.raises(TypeError, match="candidate_count"):
        await guarded_attempt(
            fence_db.sm,
            user_id=USER,
            family=FAMILY,
            subject_key="s",
            max_attempts=1,
            request_prices_usd=[0.25],
            daily_cap_usd=CAP,
            family_share_pct=SHARE,
            call=_ok,
        )
    assert await fence_db.count(MemoryAttemptFence) == 0


async def test_an_unpriced_model_still_reserves_the_floor(fence_db, clock):
    await _guard(fence_db, "s", _ok, request_prices_usd=[0.0])
    assert await fence_db.bucket(DAY) == MIN_COST_USD


async def test_the_lease_scales_with_the_candidates_the_call_may_try(fence_db, clock):
    seen = {}

    async def call():
        seen["lease"] = (await fence_db.fence("s")).leaseUntil
        return "x"

    await _guard(fence_db, "s", call, request_prices_usd=[0.25] * 3, candidate_count=3)
    assert seen["lease"] == clock.iso_after_seconds(3 * 150 + 60)


@pytest.mark.parametrize("refusal", ["settled", "over_budget"])
async def test_refused_claims_never_invoke_the_call(fence_db, clock, refusal):
    calls = []

    async def call():
        calls.append(1)
        return "x"

    if refusal == "settled":
        await _guard(fence_db, "s", call)
        expected = "already_settled"
    else:
        expected = "over_budget"
    outcome = await _guard(
        fence_db, "s", call, daily_cap_usd=0.0 if refusal == "over_budget" else CAP
    )
    assert outcome.status == expected
    assert len(calls) == (1 if refusal == "settled" else 0)


async def test_a_live_claim_blocks_a_second_concurrent_attempt(fence_db, clock):
    gate = asyncio.Event()
    entered = asyncio.Event()
    calls = []

    async def slow():
        calls.append(1)
        entered.set()
        await gate.wait()
        return "x"

    first = asyncio.ensure_future(_guard(fence_db, "s", slow))
    await entered.wait()
    assert (await _guard(fence_db, "s", slow)).status == "in_flight"
    gate.set()
    assert (await first).status == "completed"
    assert calls == [1]


# --- composition with ApiSummarizer.complete_single_attempt -------------------------------


@pytest.fixture(autouse=True)
def loopback_is_the_instance_gateway(monkeypatch):
    monkeypatch.setattr(
        "memtrunk_memory.ingestion.summarizer.instance_gateway_url", lambda: "http://loopback.test"
    )


def _summarizer():
    return ApiSummarizer(
        base_url="http://loopback.test", api_key="synthetic-key", model=MODEL
    )


def _transport(calls, *, status=200):
    def handle(request):
        calls.append(request)
        return httpx.Response(
            status,
            json={
                "id": "msg-test",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "answer"}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handle), follow_redirects=False)


@pytest.mark.parametrize("failure", ["bad_status", "persist_raises"])
async def test_single_attempt_hits_the_transport_exactly_once_across_restart_and_a_second_tick(
    fence_db, clock, failure
):
    calls = []

    async def persist(session, value):
        raise RuntimeError("bookkeeping failed after a paid success")

    async with _transport(calls, status=500 if failure == "bad_status" else 200) as client:
        with patch(
            "memtrunk_memory.ingestion.summarizer.get_single_attempt_client", return_value=client
        ):
            summarizer = _summarizer()

            async def tick():
                return await _guard(
                    fence_db,
                    "s",
                    lambda: summarizer.complete_single_attempt("system", "prompt", max_tokens=17),
                    persist=persist if failure == "persist_raises" else None,
                )

            first = await tick()
            await fence_db.restart()
            second = await tick()
            clock.advance(10_000)
            third = await tick()
    assert (first.status, second.status, third.status) == ("unknown", "exhausted", "exhausted")
    assert len(calls) == 1
    assert await fence_db.bucket(DAY) == 0.25


async def test_the_single_attempt_error_type_is_what_the_fence_records(fence_db, clock):
    async def call():
        raise SummarizerSingleAttemptError()

    assert (await _guard(fence_db, "s", call)).status == "unknown"
    assert (await fence_db.fence("s")).lastError == "SummarizerSingleAttemptError"


async def test_guard_never_touches_unrelated_tables(fence_db, clock):
    await _guard(fence_db, "s", _ok)
    async with fence_db.sm() as session:
        tables = set(
            (
                await session.execute(sa.text("SELECT name FROM sqlite_master WHERE type='table'"))
            ).scalars()
        )
    assert tables == {MemoryAttemptFence.__tablename__, DigestSpendDaily.__tablename__}


@pytest.mark.parametrize("run_id", [None, "run-x"])
async def test_the_run_gate_id_reaches_the_claim_and_defaults_to_none(fence_db, clock, run_id):
    forwarded = {}
    real_claim = attempt_fence.claim

    async def spy(sm, **kwargs):
        forwarded.update(kwargs)
        return await real_claim(sm, **{k: v for k, v in kwargs.items() if k != "run_id"})

    with patch.object(attempt_fence, "claim", spy):
        extra = {} if run_id is None else {"run_id": run_id}
        assert (await _guard(fence_db, "s", _ok, **extra)).status == "completed"
    assert forwarded["run_id"] == run_id
