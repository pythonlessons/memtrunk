"""Durable attempt/spend fence for billable upstream attempts.

One ``memory_attempt_fence`` row per (userId, family, subjectKey). ``claim`` is ONE short
transaction, committed before any network I/O: it upserts the fence row (the unique index
is the idempotency key) and reserves the attempt's worst-case price in both the user's day
bucket and the family's share bucket with guarded upserts, so the cap is enforced
atomically with the claim. Any refusal rolls the whole transaction back — a refused claim
consumes neither an attempt nor budget. ``settle`` is a CAS on id + status + nonce, so a
late or duplicate settler changes nothing, and it corrects the bucket of the STORED
``bucketDay`` so a settle after midnight cannot move today's budget.

An expired lease is taken over inside the claim's own conflict predicate (no reaper): the
takeover consumes an attempt, rotates the nonce and KEEPS the dead claim's reservation.
The reservation of an attempt whose outcome is unknown is never released.

The row holds no content: ``subject_key`` is a sha256 of the family tuple, ``lastError`` is
an exception TYPE name. This module never reads or writes request-log persistence flags
and never touches the injection ledger.
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from dataclasses import dataclass
from typing import Any, Final, Literal

from sqlalchemy import and_, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared import extensions
from ..shared.platform import clock
from ..shared.models import MemoryAttemptFence
from . import digest_spend

STARTED: Final = "started"
SETTLED: Final = "settled"
FAILED: Final = "failed"
UNKNOWN: Final = "unknown"

SettleStatus = Literal["settled", "failed", "unknown"]
ClaimStatus = Literal["claimed", "in_flight", "exhausted", "settled", "over_budget", "run_refused"]

_RETRYABLE: Final = (FAILED, UNKNOWN)
_TERMINAL: Final = frozenset({SETTLED, FAILED, UNKNOWN})
# `<day>#dedup-sweep` is already a digest_spend_daily bucket written by the dedup sweep.
RESERVED_FAMILIES: Final = frozenset({"dedup-sweep"})


@dataclass(frozen=True, slots=True)
class Claim:
    """The proof of a won claim; ``settle`` must present it (nonce included)."""

    id: int
    user_id: str
    family: str
    nonce: str
    attempt: int
    bucket_day: str
    reservation_usd: float


@dataclass(frozen=True, slots=True)
class ClaimResult:
    status: ClaimStatus
    claim: Claim | None = None


class _OverBudgetError(Exception):
    """Internal: unwinds the claim transaction so a refused reservation leaves no trace."""


class _RunRefusedError(Exception):
    """Internal: unwinds the claim transaction so a run-gate refusal leaves no trace."""


def subject_key(*parts: str | None) -> str:
    """Stable, content-free key for a family tuple: sha256 of its canonical JSON."""
    canonical = json.dumps(list(parts), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def family_bucket(bucket_day: str, family: str) -> str:
    """The digest_spend_daily bucket key holding *family*'s share of *bucket_day*'s spend."""
    return f"{bucket_day}#{family}"


async def get(
    session: AsyncSession, *, user_id: str, family: str, subject_key: str
) -> MemoryAttemptFence | None:
    return await session.scalar(
        select(MemoryAttemptFence).where(
            MemoryAttemptFence.userId == user_id,
            MemoryAttemptFence.family == family,
            MemoryAttemptFence.subjectKey == subject_key,
        )
    )


def claim_statement(insert: Any, values: dict[str, Any], now: str) -> Any:
    """The claim upsert; *insert* is the dialect's ``insert`` construct.

    Wins when the subject is new, or its row is retryable (failed/unknown), or its lease has
    strictly expired, AND attempts remain. ``attempts < maxAttempts`` is part of the conflict
    predicate, so exhaustion and the takeover are decided in the same statement as the claim.
    """
    table = MemoryAttemptFence
    stmt = insert(table).values(**values)
    return stmt.on_conflict_do_update(
        index_elements=[table.userId, table.family, table.subjectKey],
        set_={
            "status": STARTED,
            "attempts": table.attempts + 1,
            "nonce": stmt.excluded["nonce"],
            "leaseUntil": stmt.excluded["leaseUntil"],
            "bucketDay": stmt.excluded["bucketDay"],
            "reservationUsd": stmt.excluded["reservationUsd"],
            "chargedUsd": None,
            "costKnown": None,
            "settledAt": None,
            "updatedAt": stmt.excluded["updatedAt"],
        },
        where=and_(
            or_(
                table.status.in_(_RETRYABLE), and_(table.status == STARTED, table.leaseUntil < now)
            ),
            table.attempts < table.maxAttempts,
        ),
    ).returning(table.id, table.attempts)


async def claim(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    family: str,
    subject_key: str,
    max_attempts: int,
    reservation_usd: float,
    daily_cap_usd: float,
    family_share_pct: float,
    lease_s: float,
    session_id: str | None = None,
    project: str | None = None,
    run_id: str | None = None,
) -> ClaimResult:
    """Win the right to make one attempt, or learn why not; spend is untouched on any refusal.

    ``max_attempts`` is fixed by the first claim of a subject; later claims cannot raise it.
    With *run_id*, the registered extension decides inside the same transaction whether the claim
    is admitted. With no extension, or when it refuses, the claim yields ``run_refused`` and rolls
    back the fence row and both bucket reservations.
    """
    if max_attempts < 1 or lease_s <= 0 or not 0 < family_share_pct <= 100:
        raise ValueError("invalid attempt budget")
    if not math.isfinite(reservation_usd) or reservation_usd <= 0:
        raise ValueError("invalid spend reservation")
    if math.isnan(daily_cap_usd) or daily_cap_usd < 0:
        raise ValueError("invalid daily cap")
    if family in RESERVED_FAMILIES:
        raise ValueError(f"reserved family name: {family}")
    now = clock.now_iso()
    day = now[:10]
    nonce = secrets.token_hex(16)
    try:
        async with sm() as session, session.begin():
            insert = pg_insert if session.get_bind().dialect.name == "postgresql" else sqlite_insert
            stmt = claim_statement(
                insert,
                {
                    "userId": user_id,
                    "family": family,
                    "subjectKey": subject_key,
                    "sessionId": session_id,
                    "project": project,
                    "status": STARTED,
                    "attempts": 1,
                    "maxAttempts": max_attempts,
                    "nonce": nonce,
                    "leaseUntil": clock.iso_after_seconds(lease_s),
                    "bucketDay": day,
                    "reservationUsd": reservation_usd,
                    "spentUsd": 0.0,
                    "createdAt": now,
                    "updatedAt": now,
                },
                now,
            )
            if (won := (await session.execute(stmt)).first()) is None:
                return ClaimResult(await _refusal(session, user_id, family, subject_key, now))
            reserved = await digest_spend.reserve_daily_cost(
                session,
                user_id=user_id,
                bucket_day=day,
                amount_usd=reservation_usd,
                limit_usd=daily_cap_usd,
            ) and await digest_spend.reserve_daily_cost(
                session,
                user_id=user_id,
                bucket_day=family_bucket(day, family),
                amount_usd=reservation_usd,
                limit_usd=daily_cap_usd * family_share_pct / 100,
            )
            if not reserved:
                raise _OverBudgetError
            if run_id is not None and not (
                (admit := extensions.get_admit_claim_run())
                and await admit(
                    session,
                    run_id=run_id,
                    user_id=user_id,
                    reservation_usd=reservation_usd,
                    now_iso=now,
                )
            ):
                raise _RunRefusedError
            return ClaimResult(
                "claimed", Claim(won.id, user_id, family, nonce, won.attempts, day, reservation_usd)
            )
    except _OverBudgetError:
        return ClaimResult("over_budget")
    except _RunRefusedError:
        return ClaimResult("run_refused")


async def _refusal(
    session: AsyncSession, user_id: str, family: str, key: str, now: str
) -> ClaimStatus:
    row = await get(session, user_id=user_id, family=family, subject_key=key)
    assert row is not None  # a failed upsert means a conflicting row existed
    if row.status == SETTLED:
        return "settled"
    live = row.status == STARTED and (row.leaseUntil or "") >= now
    return "exhausted" if row.attempts >= row.maxAttempts and not live else "in_flight"


async def settle(
    session: AsyncSession,
    claim: Claim,
    *,
    status: SettleStatus,
    charge_usd: float,
    cost_known: bool,
    error: str | None = None,
) -> bool:
    """Close *claim* on the caller's session/transaction; False means it was fenced.

    Fenced (the row is no longer ``started`` under this claim's nonce) changes nothing, so
    the caller must not persist its product write. The bucket correction uses the STORED
    reservation and ``bucketDay``, never the caller's. An estimate (``cost_known`` False)
    must cover the whole reservation: shrinking the hold below what was reserved on an
    unknown outcome is exactly the under-count this fence exists to prevent.
    """
    if status not in _TERMINAL:
        raise ValueError(f"not a terminal status: {status}")
    if not math.isfinite(charge_usd) or charge_usd < 0:
        raise ValueError("invalid charge")
    if not cost_known and charge_usd < claim.reservation_usd:
        raise ValueError("an unknown-cost settle must charge at least its reservation")
    now = clock.now_iso()
    table = MemoryAttemptFence
    settled = (
        await session.execute(
            update(table)
            .where(
                table.id == claim.id,
                table.userId == claim.user_id,
                table.family == claim.family,
                table.status == STARTED,
                table.nonce == claim.nonce,
            )
            .values(
                status=status,
                chargedUsd=charge_usd,
                costKnown=cost_known,
                settledAt=now,
                updatedAt=now,
                leaseUntil=None,
                lastError=error,
                spentUsd=table.spentUsd + charge_usd,
            )
            .returning(table.bucketDay, table.reservationUsd)
        )
    ).first()
    if settled is None:
        return False
    for bucket in (settled.bucketDay, family_bucket(settled.bucketDay, claim.family)):
        await digest_spend.adjust_daily_cost(
            session,
            user_id=claim.user_id,
            bucket_day=bucket,
            delta_usd=charge_usd - settled.reservationUsd,
        )
    return True


__all__ = [
    "RESERVED_FAMILIES",
    "FAILED",
    "SETTLED",
    "STARTED",
    "UNKNOWN",
    "Claim",
    "ClaimResult",
    "ClaimStatus",
    "SettleStatus",
    "claim",
    "claim_statement",
    "family_bucket",
    "get",
    "settle",
    "subject_key",
]
