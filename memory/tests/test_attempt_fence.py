"""Durable attempt/spend fence: claim, takeover, settle and the atomic reservation.

Every race test runs against a REAL file database with separate connections in both SQLite
journal modes (DELETE and WAL), so the guarantees are exercised by actual writer contention,
not by one shared in-memory connection. PostgreSQL is covered statically only (compiled
statement shape): no live PostgreSQL proof exists for this fence.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import textwrap
import time

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import DigestSpendDaily, MemoryAttemptFence
from memtrunk_memory.ingestion.adjudicator import (
    DAILY_LLM_SPEND_CAP_USD,
    effective_daily_digest_cap_usd,
)
from memtrunk_memory.repositories import attempt_fence, digest_spend
from tests.attempt_fence_support import DAY, FAMILY, USER, claim_kwargs

FAMILY_BUCKET = f"{DAY}#{FAMILY}"


async def _claim(db, subject="s1", **overrides):
    return await attempt_fence.claim(db.sm, **claim_kwargs(subject, **overrides))


async def _settle(db, claim, **overrides):
    kwargs = {"status": "unknown", "charge_usd": claim.reservation_usd, "cost_known": False}
    async with db.sm() as session, session.begin():
        return await attempt_fence.settle(session, claim, **(kwargs | overrides))


# --- the claim: one live claim per subject, atomic with its reservation -------------------


async def test_concurrent_claims_on_one_subject_yield_exactly_one_claim_and_one_reservation(
    fence_db, clock
):
    results = await asyncio.gather(*(_claim(fence_db, "same") for _ in range(8)))
    assert sorted(r.status for r in results) == ["claimed"] + ["in_flight"] * 7
    assert (await fence_db.fence("same")).attempts == 1
    assert await fence_db.bucket(DAY) == 0.25
    assert await fence_db.bucket(FAMILY_BUCKET) == 0.25
    assert await fence_db.count(MemoryAttemptFence) == 1


@pytest.mark.parametrize("binding", ["day", "family"])
async def test_concurrent_claims_across_subjects_admit_exactly_the_cap_room(
    fence_db, clock, binding
):
    cap, share = (0.75, 100.0) if binding == "day" else (10.0, 7.5)
    results = await asyncio.gather(
        *(
            _claim(fence_db, f"subject-{n}", daily_cap_usd=cap, family_share_pct=share)
            for n in range(8)
        )
    )
    statuses = sorted(r.status for r in results)
    assert statuses == ["claimed"] * 3 + ["over_budget"] * 5
    assert await fence_db.bucket(DAY) == 0.75
    assert await fence_db.bucket(FAMILY_BUCKET) == 0.75
    assert await fence_db.count(MemoryAttemptFence) == 3


async def test_refused_claim_leaves_no_fence_row_and_no_bucket_change(fence_db, clock):
    refused = await _claim(fence_db, "big", reservation_usd=11.0)
    assert refused.status == "over_budget" and refused.claim is None
    assert await fence_db.fence("big") is None
    assert await fence_db.count(DigestSpendDaily) == 0


async def test_family_share_refusal_rolls_back_the_day_reservation_already_made(fence_db, clock):
    refused = await _claim(fence_db, "s", reservation_usd=0.25, family_share_pct=1.0)
    assert refused.status == "over_budget"
    assert await fence_db.bucket(DAY) is None
    assert await fence_db.fence("s") is None


async def test_unreserved_spend_already_in_the_day_bucket_counts_against_the_cap(fence_db, clock):
    await digest_spend.add_daily_cost(fence_db.sm, user_id=USER, bucket_day=DAY, cost_usd=9.9)
    assert (await _claim(fence_db, "s")).status == "over_budget"
    assert await fence_db.bucket(DAY) == 9.9


async def test_zero_cap_admits_nothing(fence_db, clock):
    assert (await _claim(fence_db, "s", daily_cap_usd=0.0)).status == "over_budget"


async def _reserve(db, amount, limit):
    async with db.sm() as session, session.begin():
        return await digest_spend.reserve_daily_cost(
            session, user_id=USER, bucket_day=DAY, amount_usd=amount, limit_usd=limit
        )


async def test_concurrent_reservers_on_one_bucket_never_exceed_the_limit(fence_db, clock):
    results = await asyncio.gather(*(_reserve(fence_db, 0.25, 1.0) for _ in range(12)))
    assert sorted(results) == [False] * 8 + [True] * 4
    assert await fence_db.bucket(DAY) == 1.0


async def test_a_refused_reserve_neither_creates_nor_changes_a_bucket(fence_db, clock):
    assert await _reserve(fence_db, 2.0, 1.0) is False
    assert await fence_db.bucket(DAY) is None
    assert await _reserve(fence_db, 0.75, 1.0) is True
    assert await _reserve(fence_db, 0.5, 1.0) is False
    assert await fence_db.bucket(DAY) == 0.75


# --- attempts: durable, bounded, never reset by a restart ---------------------------------


async def test_restart_keeps_attempts_and_bounds_them_at_max_attempts(fence_db, clock):
    for expected in (1, 2):
        result = await _claim(fence_db, "s", max_attempts=2)
        assert result.status == "claimed" and result.claim.attempt == expected
        assert await _settle(fence_db, result.claim)
        await fence_db.restart()
    assert (await _claim(fence_db, "s", max_attempts=2)).status == "exhausted"
    row = await fence_db.fence("s")
    assert (row.attempts, row.maxAttempts, row.status) == (2, 2, "unknown")
    assert await fence_db.bucket(DAY) == 0.5


async def test_max_attempts_is_fixed_by_the_first_claim_and_never_overwritten_by_a_win(
    fence_db, clock
):
    first = await _claim(fence_db, "s", max_attempts=2)
    await _settle(fence_db, first.claim)
    second = await _claim(fence_db, "s", max_attempts=99)
    assert (second.status, second.claim.attempt) == ("claimed", 2)
    await _settle(fence_db, second.claim)
    assert (await _claim(fence_db, "s", max_attempts=99)).status == "exhausted"
    assert (await fence_db.fence("s")).maxAttempts == 2


async def test_failed_and_unknown_are_retryable_but_settled_never_is(fence_db, clock):
    for status in ("failed", "unknown"):
        subject = f"retry-{status}"
        first = await _claim(fence_db, subject)
        await _settle(fence_db, first.claim, status=status)
        assert (await _claim(fence_db, subject)).claim.attempt == 2
    done = await _claim(fence_db, "done")
    await _settle(fence_db, done.claim, status="settled")
    assert (await _claim(fence_db, "done")).status == "settled"


# --- crash recovery: lease takeover, nonce rotation, fenced late settler ------------------


async def test_expired_lease_is_taken_over_and_the_stale_settler_is_fenced(fence_db, clock):
    first = (await _claim(fence_db, "s")).claim
    assert (await _claim(fence_db, "s")).status == "in_flight"
    clock.advance(211)
    second = (await _claim(fence_db, "s")).claim
    assert (second.attempt, second.nonce != first.nonce) == (2, True)
    assert await fence_db.bucket(DAY) == 0.5

    assert await _settle(fence_db, first) is False
    row = await fence_db.fence("s")
    assert (row.status, row.nonce, row.chargedUsd, row.spentUsd) == (
        "started",
        second.nonce,
        None,
        0,
    )
    assert await fence_db.bucket(DAY) == 0.5

    assert await _settle(fence_db, second) is True
    assert (await fence_db.fence("s")).spentUsd == 0.25
    assert await fence_db.bucket(DAY) == 0.5


async def test_takeover_never_exceeds_max_attempts(fence_db, clock):
    await _claim(fence_db, "s", max_attempts=1)
    clock.advance(10_000)
    assert (await _claim(fence_db, "s", max_attempts=1)).status == "exhausted"
    assert (await fence_db.fence("s")).attempts == 1


async def test_lease_boundary_is_strictly_less_than(fence_db, clock):
    await _claim(fence_db, "s", lease_s=100.0)
    clock.advance(100)
    assert (await _claim(fence_db, "s", lease_s=100.0)).status == "in_flight"
    clock.advance(0.001)
    assert (await _claim(fence_db, "s", lease_s=100.0)).status == "claimed"


async def test_concurrent_takeover_of_one_expired_lease_has_a_single_winner(fence_db, clock):
    await _claim(fence_db, "s")
    clock.advance(211)
    results = await asyncio.gather(*(_claim(fence_db, "s") for _ in range(6)))
    assert sorted(r.status for r in results) == ["claimed"] + ["in_flight"] * 5
    assert (await fence_db.fence("s")).attempts == 2
    assert await fence_db.bucket(DAY) == 0.5


# --- settle ------------------------------------------------------------------------------


async def test_settle_is_a_nonce_cas_and_applies_exactly_once(fence_db, clock):
    claim = (await _claim(fence_db, "s")).claim
    assert await _settle(fence_db, claim, status="settled") is True
    assert await _settle(fence_db, claim, status="unknown") is False
    forged = attempt_fence.Claim(
        claim.id, USER, FAMILY, "0" * 32, 1, claim.bucket_day, claim.reservation_usd
    )
    assert await _settle(fence_db, forged) is False
    row = await fence_db.fence("s")
    assert (row.status, row.chargedUsd, row.costKnown, row.spentUsd) == (
        "settled",
        0.25,
        False,
        0.25,
    )
    assert row.settledAt and row.leaseUntil is None
    assert await fence_db.bucket(DAY) == 0.25


async def test_concurrent_settlers_apply_the_correction_once(fence_db, clock):
    claim = (await _claim(fence_db, "s")).claim
    results = await asyncio.gather(
        *(
            _settle(fence_db, claim, status="failed", charge_usd=0.0, cost_known=True)
            for _ in range(6)
        )
    )
    assert sorted(results) == [False] * 5 + [True]
    assert await fence_db.bucket(DAY) == 0.0
    assert (await fence_db.fence("s")).spentUsd == 0.0


async def test_known_cost_settle_corrects_both_buckets_by_the_signed_delta(fence_db, clock):
    claim = (await _claim(fence_db, "s")).claim
    await _settle(fence_db, claim, status="settled", charge_usd=0.1, cost_known=True)
    assert await fence_db.bucket(DAY) == pytest.approx(0.1)
    assert await fence_db.bucket(FAMILY_BUCKET) == pytest.approx(0.1)
    assert (await fence_db.fence("s")).costKnown is True


async def test_unknown_cost_below_the_reservation_raises_and_changes_nothing(fence_db, clock):
    claim = (await _claim(fence_db, "s")).claim
    with pytest.raises(ValueError, match="at least its reservation"):
        await _settle(fence_db, claim, charge_usd=0.1, cost_known=False)
    assert (await fence_db.fence("s")).status == "started"
    assert await fence_db.bucket(DAY) == 0.25


async def test_unknown_outcome_keeps_the_reservation_held(fence_db, clock):
    claim = (await _claim(fence_db, "s")).claim
    await _settle(fence_db, claim, error="TimeoutError")
    assert await fence_db.bucket(DAY) == 0.25
    assert await fence_db.bucket(FAMILY_BUCKET) == 0.25
    assert (await fence_db.fence("s")).lastError == "TimeoutError"


async def test_settle_after_midnight_corrects_the_stored_claim_day_not_today(fence_db, clock):
    clock.advance(13 * 3600 + 59 * 60 + 30)
    claim = (await _claim(fence_db, "s")).claim
    assert claim.bucket_day == DAY
    clock.advance(60)
    await _settle(fence_db, claim, status="failed", charge_usd=0.0, cost_known=True)
    assert await fence_db.bucket(DAY) == 0.0
    assert await fence_db.bucket("2026-03-02") is None
    assert await fence_db.bucket("2026-03-02#agent-report") is None


async def test_settle_with_a_missing_bucket_row_raises_and_rolls_back_the_cas(fence_db, clock):
    claim = (await _claim(fence_db, "s")).claim
    async with fence_db.sm() as session, session.begin():
        await session.execute(
            sa.delete(DigestSpendDaily).where(DigestSpendDaily.bucketDay == FAMILY_BUCKET)
        )
    with pytest.raises(digest_spend.SpendBucketMissingError):
        await _settle(fence_db, claim, status="failed", charge_usd=0.0, cost_known=True)
    row = await fence_db.fence("s")
    assert (row.status, row.nonce) == ("started", claim.nonce)
    assert await fence_db.bucket(DAY) == 0.25


async def test_correction_is_clamped_at_zero_against_float_drift(fence_db, clock):
    claim = (await _claim(fence_db, "s")).claim
    async with fence_db.sm() as session, session.begin():
        await session.execute(sa.update(DigestSpendDaily).values(costUsd=0.1))
    await _settle(fence_db, claim, status="failed", charge_usd=0.0, cost_known=True)
    assert await fence_db.bucket(DAY) == 0.0
    assert await fence_db.bucket(FAMILY_BUCKET) == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"status": "started"},
        {"charge_usd": -1.0},
        {"charge_usd": float("nan")},
        {"charge_usd": float("inf")},
    ],
)
async def test_settle_rejects_malformed_input_before_touching_the_row(fence_db, clock, kwargs):
    claim = (await _claim(fence_db, "s")).claim
    with pytest.raises(ValueError):
        await _settle(fence_db, claim, **kwargs)
    assert (await fence_db.fence("s")).status == "started"


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_attempts": 0},
        {"lease_s": 0.0},
        {"family_share_pct": 0.0},
        {"family_share_pct": 100.5},
        {"reservation_usd": 0.0},
        {"reservation_usd": float("nan")},
        {"daily_cap_usd": -1.0},
        {"daily_cap_usd": float("nan")},
        {"family": "dedup-sweep"},
    ],
)
async def test_claim_rejects_malformed_budget_before_any_write(fence_db, clock, overrides):
    with pytest.raises(ValueError):
        await _claim(fence_db, "s", **overrides)
    assert await fence_db.count(MemoryAttemptFence) == 0


async def test_an_infinite_cap_means_unlimited(fence_db, clock):
    result = await _claim(fence_db, "s", daily_cap_usd=float("inf"))
    assert result.status == "claimed"
    assert await fence_db.bucket(DAY) == 0.25


async def test_users_are_isolated_and_a_forged_claim_cannot_settle_another_users_row(
    fence_db, clock
):
    mine = (await _claim(fence_db, "same")).claim
    theirs = (await _claim(fence_db, "same", user_id="user-2")).claim
    assert theirs is not None and theirs.id != mine.id and theirs.nonce != mine.nonce
    assert (await fence_db.fence("same", user_id="user-2")).attempts == 1

    for forged in (
        attempt_fence.Claim(mine.id, "user-2", FAMILY, mine.nonce, 1, DAY, 0.25),
        attempt_fence.Claim(mine.id, USER, "other-family", mine.nonce, 1, DAY, 0.25),
        attempt_fence.Claim(theirs.id, USER, FAMILY, theirs.nonce, 1, DAY, 0.25),
    ):
        assert await _settle(fence_db, forged) is False
    assert (await fence_db.fence("same")).status == "started"
    assert (await fence_db.fence("same", user_id="user-2")).status == "started"
    assert await fence_db.bucket(DAY) == 0.25

    assert await _settle(fence_db, mine) is True
    assert (await fence_db.fence("same", user_id="user-2")).status == "started"


# --- subject key and statement shape ------------------------------------------------------


def test_subject_key_is_a_deterministic_hash_that_does_not_carry_the_input():
    key = attempt_fence.subject_key("sess-1", "agent-secret-id", "proj")
    assert key == attempt_fence.subject_key("sess-1", "agent-secret-id", "proj")
    assert len(key) == 64 and "agent-secret-id" not in key
    assert attempt_fence.subject_key("a", "b") != attempt_fence.subject_key("ab")
    assert attempt_fence.subject_key("a", None) != attempt_fence.subject_key("a", "")


def test_postgresql_claim_and_reserve_statements_keep_their_guards_in_one_statement():
    from sqlalchemy.dialects.postgresql import insert

    values = {
        "userId": "u",
        "family": "f",
        "subjectKey": "k",
        "status": "started",
        "attempts": 1,
        "maxAttempts": 2,
        "nonce": "n",
        "leaseUntil": "2026-03-01T10:03:30.000Z",
        "bucketDay": "2026-03-01",
        "reservationUsd": 0.25,
        "spentUsd": 0.0,
        "createdAt": "t",
        "updatedAt": "t",
    }
    claim_sql = str(
        attempt_fence.claim_statement(insert, values, "2026-03-01T10:00:00.000Z").compile(
            dialect=postgresql.dialect()
        )
    )
    assert 'ON CONFLICT ("userId", family, "subjectKey") DO UPDATE' in claim_sql
    assert "attempts = (memory_attempt_fence.attempts + " in claim_sql
    assert claim_sql.index("DO UPDATE") < claim_sql.index("WHERE") < claim_sql.index("RETURNING")
    where = claim_sql[claim_sql.index("WHERE") : claim_sql.index("RETURNING")]
    assert "memory_attempt_fence.status IN" in where
    assert 'memory_attempt_fence."leaseUntil" <' in where
    assert 'memory_attempt_fence.attempts < memory_attempt_fence."maxAttempts"' in where

    reserve_sql = str(
        digest_spend.reserve_statement(
            insert, user_id="u", bucket_day="d", amount_usd=0.25, limit_usd=1.0
        ).compile(dialect=postgresql.dialect())
    )
    assert 'ON CONFLICT ("userId", "bucketDay") DO UPDATE' in reserve_sql
    assert (
        reserve_sql.index("DO UPDATE") < reserve_sql.index("WHERE") < reserve_sql.index("RETURNING")
    )
    assert 'digest_spend_daily."costUsd" + excluded."costUsd" <=' in reserve_sql


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ({}, DAILY_LLM_SPEND_CAP_USD),
        ({"dailyDigestSpendCapUsd": 50.0}, 50.0),
        ({"dailyDigestSpendCapUsd": 0}, 0.0),
        ({"dailyDigestSpendCapUsd": "junk"}, DAILY_LLM_SPEND_CAP_USD),
        ({"dailyDigestSpendCapUsd": 9e9}, 1_000_000.0),
    ],
)
def test_effective_daily_cap_resolves_like_the_adjudicators_inline_read(
    monkeypatch, stored, expected
):
    monkeypatch.setattr(knob_store, "knob_snapshot", lambda: stored)
    assert effective_daily_digest_cap_usd() == expected


_CHILD = textwrap.dedent(
    """
    import asyncio, os, sys
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from memtrunk_memory.repositories import attempt_fence

    async def main(path, lease_s, crash):
        engine = create_async_engine(f"sqlite+aiosqlite:///{path}", connect_args={"timeout": 60})
        sm = async_sessionmaker(engine, expire_on_commit=False)
        result = await attempt_fence.claim(
            sm, user_id="user-1", family="agent-report", subject_key="s", max_attempts=2,
            reservation_usd=0.25, daily_cap_usd=10.0, family_share_pct=50.0, lease_s=lease_s,
        )
        print(result.status, result.claim.attempt if result.claim else 0)
        if result.claim and crash == "0":
            async with sm() as session, session.begin():
                await attempt_fence.settle(
                    session, result.claim, status="unknown",
                    charge_usd=0.25, cost_known=False,
                )
        sys.stdout.flush()
        os._exit(0) if crash == "1" else await engine.dispose()

    asyncio.run(main(sys.argv[1], float(sys.argv[2]), sys.argv[3]))
    """
)


def _child(path, lease_s, crash):
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, str(path), str(lease_s), crash],
        capture_output=True,
        text=True,
        cwd=path.parent,
        env=os.environ | {"DATABASE_URL": "", "DIRECT_DATABASE_URL": ""},
    )
    assert out.returncode == 0, out.stderr
    status, attempt = out.stdout.split()[-2:]
    return status, int(attempt)


async def test_attempts_and_a_crashed_claim_survive_real_process_restarts(fence_db):
    assert _child(fence_db.path, 0.05, "1") == ("claimed", 1)
    time.sleep(0.3)
    taken = await attempt_fence.claim(fence_db.sm, **claim_kwargs("s", max_attempts=2))
    assert (taken.status, taken.claim.attempt) == ("claimed", 2)
    assert await _settle(fence_db, taken.claim)
    assert _child(fence_db.path, 60, "0") == ("exhausted", 0)
    row = await fence_db.fence("s")
    assert (row.attempts, row.maxAttempts, row.status) == (2, 2, "unknown")
    assert row.nonce == taken.claim.nonce
