"""The charge of a digest to the daily spend, and what the job of a stopped digest does next."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from datetime import UTC, date, datetime, timedelta
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import consolidation_jobs, digest_spend
from ..shared.platform.logs import logger
from . import digest_cap
from .spend_meter import SpendMeter


def reclaimed(job: Mapping[str, Any]) -> bool:
    """Whether the queue took *job* back from a run that did not end."""
    return job.get("lastDeferError") == consolidation_jobs.RECLAIMED


def digest_call(job: Mapping[str, Any]) -> AbstractContextManager[None]:
    """``digest_cap.person`` for the digest call of *job*."""
    return digest_cap.person(job["userId"], job_id=job["id"], reclaimed=reclaimed(job))


def not_before(job_id: int) -> str | None:
    """The time before which the job *job_id* must not run again. After a cap refused its digest
    call a further request, this is the next UTC day, so one day costs the job one attempt. A run
    on the same day could find the fallback summarizer at its cap, and read the turns that the
    refusal left with no model."""
    if (day := digest_cap.capped_day(job_id)) is None:
        return None
    return f"{date.fromisoformat(day) + timedelta(days=1)}T00:00:00.000Z"


async def release(
    sm: async_sessionmaker[AsyncSession],
    job: Mapping[str, Any],
    *,
    defer_sec: float | None = None,
    **fields: Any,
) -> None:
    """``consolidation_jobs.release``, with a delay that also lasts until ``not_before``."""
    if until := not_before(job["id"]):
        wait = (datetime.fromisoformat(until) - datetime.now(UTC)).total_seconds()
        defer_sec = max(defer_sec or 0.0, wait)
    await consolidation_jobs.release(sm, job, defer_sec=defer_sec, **fields)


async def add_digest_spend(
    sm: async_sessionmaker[AsyncSession],
    meter: SpendMeter,
    *,
    user_id: str,
    bucket_day: str,
    cost_usd: float,
) -> None:
    """Add the spend of the attempts of *meter* to the daily spend. Never raises."""
    meter.settled = True
    try:
        await digest_spend.finish_despite_cancel(
            digest_spend.add_daily_cost(
                sm, user_id=user_id, bucket_day=bucket_day, cost_usd=cost_usd
            )
        )
    except Exception as exc:  # noqa: BLE001 - a charge failure must not change the job outcome
        logger.warn(f"[MemoryConsolidation] spend accounting failed: {type(exc).__name__}")


async def charge_failed_digest(
    sm: async_sessionmaker[AsyncSession],
    meter: SpendMeter,
    *,
    job: Mapping[str, Any],
    estimate: float,
    bucket_day: str,
) -> None:
    """Charge the calls of a digest that stored nothing, one time. No call, or only calls that
    cost nothing, add nothing. The batch then drops the estimate of the job in each case."""
    if not meter.settled and (cost := meter.charge(estimate, llm_served=False)) > 0:
        await add_digest_spend(
            sm, meter, user_id=job["userId"], bucket_day=bucket_day, cost_usd=cost
        )
    digest_cap.charged(job["id"])
