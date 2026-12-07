"""Claim -> upstream call -> settle composition over the durable attempt fence.

``guarded_attempt`` is the only sanctioned way to put a billable upstream call behind the
fence: the claim (with its spend reservation) is committed BEFORE ``call`` runs, ``call``
holds no database session, and every exit from ``call`` — success, any exception including
``SummarizerSingleAttemptError`` ("outcome may be unknown"), or cancellation — settles the
claim at its full reservation with ``cost_known=False``. The reservation is never released
on an unknown outcome; there is no actual-cost metering yet, so a success is charged the
same floored reservation. Product writes ride the settle transaction (``persist``), after the
nonce CAS, so a fenced (taken-over) attempt writes nothing.

The reservation must cover EVERY upstream request ``call`` can emit: a strict single-attempt
family passes one price; a failover chain passes one worst-case price per candidate it may
try and states how many it may try, and a reservation priced for fewer is rejected before
anything is claimed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Final, Generic, Literal, TypeVar

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.platform.logs import logger
from ..repositories import attempt_fence

T = TypeVar("T")

MIN_COST_USD: Final = 0.005
_CALL_TIMEOUT_S: Final = 150.0
_LEASE_SKEW_S: Final = 60.0

AttemptStatus = Literal[
    "completed",
    "unknown",
    "fenced",
    "already_settled",
    "in_flight",
    "exhausted",
    "over_budget",
    "run_refused",
]
_REFUSALS: Final[dict[attempt_fence.ClaimStatus, AttemptStatus]] = {
    "settled": "already_settled",
    "in_flight": "in_flight",
    "exhausted": "exhausted",
    "over_budget": "over_budget",
    "run_refused": "run_refused",
}


@dataclass(frozen=True, slots=True)
class AttemptOutcome(Generic[T]):
    status: AttemptStatus
    value: T | None = None


async def _close(
    sm: async_sessionmaker[AsyncSession],
    claim: attempt_fence.Claim,
    *,
    status: attempt_fence.SettleStatus,
    error: str | None = None,
    product: Callable[[AsyncSession], Awaitable[None]] | None = None,
) -> bool:
    """One transaction: nonce-CAS settle at the full reservation, then the product write."""
    async with sm() as session, session.begin():
        if not await attempt_fence.settle(
            session,
            claim,
            status=status,
            charge_usd=claim.reservation_usd,
            cost_known=False,
            error=error,
        ):
            return False
        if product is not None:
            await product(session)
        return True


async def _close_shielded(
    sm: async_sessionmaker[AsyncSession],
    claim: attempt_fence.Claim,
    *,
    status: attempt_fence.SettleStatus,
    error: str | None = None,
    product: Callable[[AsyncSession], Awaitable[None]] | None = None,
) -> bool:
    """``_close`` that survives cancellation of the awaiting task: it keeps running."""
    return await asyncio.shield(
        asyncio.ensure_future(_close(sm, claim, status=status, error=error, product=product))
    )


async def _close_unknown(
    sm: async_sessionmaker[AsyncSession], claim: attempt_fence.Claim, family: str, error: str
) -> AttemptStatus:
    """Best-effort unknown settle: a failure leaves the claim ``started`` and its reservation
    held until the lease lapses and a takeover consumes an attempt — never a lost charge."""
    try:
        return (
            "unknown"
            if await _close_shielded(sm, claim, status="unknown", error=error)
            else "fenced"
        )
    except Exception as exc:  # noqa: BLE001 — the reservation already holds the spend
        logger.warn(f"[AttemptGuard] {family} unknown-settle failed: {type(exc).__name__}")
        return "unknown"


async def guarded_attempt(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    family: str,
    subject_key: str,
    max_attempts: int,
    request_prices_usd: Sequence[float],
    daily_cap_usd: float,
    family_share_pct: float,
    call: Callable[[], Awaitable[T]],
    candidate_count: int,
    persist: Callable[[AsyncSession, T], Awaitable[None]] | None = None,
    session_id: str | None = None,
    project: str | None = None,
    run_id: str | None = None,
) -> AttemptOutcome[T]:
    """Run *call* at most once per claim, behind the fence; see the module docstring.

    With *run_id* the claim is also gated on that backfill run's remaining spend and item
    room; a refusal returns ``run_refused`` without running *call*.
    """
    if len(request_prices_usd) < candidate_count:
        raise ValueError("reservation must price every candidate the guarded call may try")
    reservation = sum(max(price, MIN_COST_USD) for price in request_prices_usd)
    claimed = await attempt_fence.claim(
        sm,
        user_id=user_id,
        family=family,
        subject_key=subject_key,
        max_attempts=max_attempts,
        reservation_usd=reservation,
        daily_cap_usd=daily_cap_usd,
        family_share_pct=family_share_pct,
        lease_s=_CALL_TIMEOUT_S * len(request_prices_usd) + _LEASE_SKEW_S,
        session_id=session_id,
        project=project,
        run_id=run_id,
    )
    if (claim := claimed.claim) is None:
        return AttemptOutcome(_REFUSALS[claimed.status])
    try:
        value = await call()
    except asyncio.CancelledError:
        await _close_unknown(sm, claim, family, "CancelledError")
        raise
    except Exception as exc:  # noqa: BLE001 — any failure after the send is an unknown outcome
        return AttemptOutcome(await _close_unknown(sm, claim, family, type(exc).__name__))
    product = None if persist is None else lambda session: persist(session, value)
    try:
        if not await _close_shielded(sm, claim, status="settled", product=product):
            return AttemptOutcome("fenced")
    except Exception as exc:  # noqa: BLE001 — a failed product write must not release the spend
        logger.warn(f"[AttemptGuard] {family} settle failed: {type(exc).__name__}")
        return AttemptOutcome(await _close_unknown(sm, claim, family, type(exc).__name__))
    return AttemptOutcome("completed", value)


__all__ = ["MIN_COST_USD", "AttemptOutcome", "AttemptStatus", "guarded_attempt"]
