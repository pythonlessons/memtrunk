"""The batch and the daily spend of the mining stage, which extracts facts and procedures from
old digests.

Each group of one user and one project records its extraction calls in its own meter and is charged
one time, after the calls. The adjudicator of the plans charges its own calls under its own meter.
So the meter of the group takes an adjudicator call only when a cancel ends that call.

Two caps stop the stage from starting a group: the daily digest spend cap of the user, and the cap
of the fallback summarizer. A group that started makes its second call.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import digest_spend, session_memory
from ..shared.platform.logs import logger
from .adjudicator import effective_daily_digest_cap_usd
from .consolidation_memory_gate import DeepGateCache, deep_memory_enabled_for, memory_off_verdict
from .spend_meter import SpendMeter, spend_meter_scope
from .summarizer import Summarizer
from .summarizer_resolution import (
    _is_llm_summarizer,
    llm_summarizer_available_for,
    resolve_summarizer_for_user,
)

Resolver = Callable[[async_sessionmaker[AsyncSession], str, str], Awaitable[list[Summarizer]]]


def _today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


async def at_daily_cap(sm: async_sessionmaker[AsyncSession], user_id: str) -> bool:
    """Whether *user_id* is at the daily cap. A failed read counts as at the cap."""
    try:
        spent = await digest_spend.get_daily_cost(sm, user_id=user_id, bucket_day=_today())
    except Exception as exc:  # noqa: BLE001 - err toward NOT spending
        logger.warn(f"[MemoryConsolidation] budget lookup failed: {type(exc).__name__}")
        return True
    return spent >= effective_daily_digest_cap_usd()


async def at_fallback_cap(
    sm: async_sessionmaker[AsyncSession], user_id: str, resolve: Resolver
) -> bool:
    """Whether the cap of the fallback summarizer holds back a mining call of *user_id*: a task has
    no LLM candidate, but it would have one with no cap. An extractive or an empty chain would stamp
    the digests with no facts and no procedures. Both tasks count, because a group that starts
    makes both calls."""
    for task in ("facts", "procedures"):
        if any(map(_is_llm_summarizer, await resolve(sm, user_id, task))):
            continue
        if await llm_summarizer_available_for(sm, user_id, task):
            return True
    return False


async def at_a_cap(
    sm: async_sessionmaker[AsyncSession],
    user_id: str,
    resolve: Resolver = resolve_summarizer_for_user,
) -> bool:
    """Whether the stage may start no group for *user_id* now."""
    return await at_daily_cap(sm, user_id) or await at_fallback_cap(sm, user_id, resolve)


def by_group(digests: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """*digests* by user and project, in the order of the first digest of each group."""
    groups: dict[tuple[str, str | None], list[dict[str, Any]]] = {}
    for digest in digests:
        groups.setdefault((digest["userId"], digest.get("project")), []).append(digest)
    return list(groups.values())


async def minable_digests(
    sm: async_sessionmaker[AsyncSession], *, limit: int
) -> list[dict[str, Any]]:
    """The oldest unconsumed digests that the stage may mine now, at most *limit*.

    A digest is held back when its user is at a cap or has memory hard off, or when Deep memory is
    off for its project. It stays unmarked for a later run, with no limit of attempts. It takes no
    place in the batch, so the read goes on until the batch is full or no digest is left. A failed
    memory-off lookup mines nothing. A failed Deep switch read holds its user back for this call.
    A new digest is consumed when it is made, so in practice few digests reach this read.
    """
    batch: list[dict[str, Any]] = []
    checked: set[str] = set()
    held: set[str] = set()
    gate_cache: DeepGateCache = {}
    after: tuple[str, int] | None = None
    while len(batch) < limit and (
        page := await session_memory.get_unconsumed_digests(
            sm, limit=limit, without_users=held, after=after
        )
    ):
        after = page[-1]["ts"], page[-1]["id"]
        if users := {digest["userId"] for digest in page} - checked:
            checked |= users
            memory_off, error = await memory_off_verdict(sm, users)
            if error is not None:
                return []
            held |= memory_off
            held |= {user_id for user_id in users - memory_off if await at_a_cap(sm, user_id)}
        for digest in page:
            user_id, project = digest["userId"], digest.get("project")
            if user_id in held:
                continue
            if await deep_memory_enabled_for(sm, user_id, project, gate_cache):
                batch.append(digest)
            elif project is not None and user_id not in gate_cache:
                held.add(user_id)  # The switch read failed. Do not repeat it for each digest.
    return batch[:limit]


@asynccontextmanager
async def charged_group(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, estimate: float
) -> AsyncIterator[SpendMeter]:
    """Record the calls of one group in a new meter and add their cost to the daily spend at the
    end, also when the context ends with an error or a cancel. The caller sets ``served_llm``. A
    group with no paid call adds nothing."""
    meter = SpendMeter()
    try:
        with spend_meter_scope(meter):
            yield meter
    finally:
        if (cost := meter.charge(estimate, llm_served=bool(meter.served_llm))) > 0:
            try:
                await digest_spend.finish_despite_cancel(
                    digest_spend.add_daily_cost(
                        sm, user_id=user_id, bucket_day=_today(), cost_usd=cost
                    )
                )
            except Exception as exc:  # noqa: BLE001 - a charge failure must not change the outcome
                logger.warn(f"[MemoryConsolidation] spend accounting failed: {type(exc).__name__}")
