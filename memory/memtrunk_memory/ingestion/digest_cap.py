"""The daily cap of the requests that a digest chunk sends after its first one.

The admission of a batch reserves one output for each chunk, so it covers the first request of each
chunk. Each further request, after a cut answer or a failed quality gate, reserves its estimate in
the daily spend before it goes out, with one guarded write. Then it settles with its cost. When the
cap does not allow a request, the chunk sends nothing more, with this model or another one. The job
of the call then waits for the next UTC day.

The first request of a chunk to a second model, after a failover, has no reservation, and the
admission does not cover it.

A database error in a reservation is no refusal. The digest call sends no further request to any
model, and it ends with that error.

The limit of that write is ``dailyDigestSpendCapUsd`` less what the batch still holds for the first
requests of its jobs. Another process does not see those held estimates. The guarded write alone
holds two further requests apart. A candidate of the fallback summarizer also stays under the cap of
that summarizer, without the held estimates. Outside a worker batch, such as a direct call, no
request is checked.

A reservation settles when its request ends. It then holds the known cost of the request. A request
with an answer holds at least 0.005 USD, also when its cost is zero. A request with no answer and a
known cost of zero, such as one that the provider refuses, gives the whole amount back. A cancel
that arrives before the request starts gives it back too. A request that started and has no known
cost keeps its estimate. A process that dies keeps each open reservation until the UTC day ends, at
most one for each request that was open. The next run of such a job sends no further request, so
repeated crashes of one job add nothing more.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator, Hashable, Iterable, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any
from weakref import WeakKeyDictionary

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import digest_spend
from ..shared.platform.logs import logger
from ..shared.pricing_catalog import estimate_cost_with_registry
from .spend_meter import _MIN_COST_USD, SpendMeter, spend_meter_scope


@dataclass(slots=True)
class _Batch:
    sm: async_sessionmaker[AsyncSession]
    bucket_day: str
    cap_usd: float
    # The estimate of each job that has not yet charged it, by job id.
    held: dict[int, tuple[str, float]]
    # The jobs whose digest call a cap refused a further request.
    capped: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _Person:
    """One digest call of one person, with all its chunks and models."""

    user_id: str
    job_id: int | None = None
    # The run before this one did not come back, so this one sends no further request.
    reclaimed: bool = False
    closed: set[Hashable] = field(default_factory=set)
    # The database error of a reservation. After it, the call sends no request.
    fault: Exception | None = None


_BATCH: ContextVar[_Batch | None] = ContextVar("digest_cap_batch", default=None)
_PERSON: ContextVar[_Person | None] = ContextVar("digest_cap_person", default=None)
# The cap of a fallback summarizer, by candidate.
_OWN_CAPS: WeakKeyDictionary[Any, float] = WeakKeyDictionary()


@contextmanager
def batch(
    sm: async_sessionmaker[AsyncSession],
    *,
    bucket_day: str,
    cap_usd: float,
    held: Iterable[tuple[int, str, float]],
) -> Iterator[None]:
    """Check the further requests of the digest calls of one batch. *held* is the job id, the
    person and the estimate of each admitted job."""
    jobs = {job_id: (user_id, estimate) for job_id, user_id, estimate in held}
    token = _BATCH.set(_Batch(sm, bucket_day, cap_usd, jobs))
    try:
        yield
    finally:
        _BATCH.reset(token)


@contextmanager
def person(user_id: str, *, job_id: int | None = None, reclaimed: bool = False) -> Iterator[None]:
    """One digest call for *user_id*, with its failover to other models. It is the call of the job
    *job_id*. *reclaimed* says that the queue took that job back from a run that did not end.

    A database error of a reservation is the error of the whole call, also when another chunk or
    another model went on."""
    if job_id is not None and (state := _BATCH.get()) is not None:
        state.capped.discard(job_id)
    call = _Person(user_id, job_id, reclaimed)
    token = _PERSON.set(call)
    try:
        yield
    except Exception as exc:
        if call.fault is None or exc is call.fault:
            raise
        raise call.fault from exc
    else:
        if call.fault is not None:
            raise call.fault
    finally:
        _PERSON.reset(token)


def capped_day(job_id: int) -> str | None:
    """The UTC day of the batch, when a cap refused the digest call of *job_id* a further
    request."""
    state = _BATCH.get()
    return state.bucket_day if state is not None and job_id in state.capped else None


def charged(job_id: int) -> None:
    """The charge of *job_id* is done, also a charge of nothing. The batch drops its estimate."""
    if (state := _BATCH.get()) is not None:
        state.held.pop(job_id, None)


def limit_candidate(model: Any, cap_usd: float) -> None:
    """*model* has a daily cap of its own, below which its further requests stay too."""
    _OWN_CAPS[model] = cap_usd


def request_estimate(provider: str, model: str, *, input_chars: int, output_tokens: int) -> float:
    """The estimate of one request with its full output, with the floor of the digest estimate
    for a price that is not known."""
    try:
        priced = estimate_cost_with_registry(
            provider, model, input_tokens=input_chars // 4, output_tokens=output_tokens
        )
    except Exception as exc:  # noqa: BLE001 - an estimate must never break the digest
        logger.debug(f"[MemoryConsolidation] request estimate defaulted: {type(exc).__name__}")
        priced = 0.0
    return max(priced, _MIN_COST_USD)


async def _reserve(state: _Batch, user_id: str, amount: float, own_cap: float) -> bool:
    held = sum(estimate for owner, estimate in state.held.values() if owner == user_id)
    async with state.sm() as session, session.begin():
        return await digest_spend.reserve_daily_cost(
            session,
            user_id=user_id,
            bucket_day=state.bucket_day,
            amount_usd=amount,
            limit_usd=min(state.cap_usd - held, own_cap),
            # The charge of the job counts the digest.
            digest_count=0,
        )


async def _reserve_to_send(state: _Batch, user_id: str, amount: float, own_cap: float) -> bool:
    """``_reserve`` that a cancel cannot leave behind: no request follows, so the amount goes
    back."""
    task = asyncio.ensure_future(_reserve(state, user_id, amount, own_cap))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # A reservation that failed took nothing, and the cancel stays the outcome.
        await asyncio.wait({task})
        if task.exception() is None and task.result():
            await digest_spend.finish_despite_cancel(_settle(state, user_id, -amount))
        raise


async def _settle(state: _Batch, user_id: str, delta: float) -> None:
    try:
        async with state.sm() as session, session.begin():
            await digest_spend.adjust_daily_cost(
                session, user_id=user_id, bucket_day=state.bucket_day, delta_usd=delta
            )
    except Exception as exc:  # noqa: BLE001 - the reservation stays, which counts too much
        logger.warn(f"[MemoryConsolidation] spend settlement failed: {type(exc).__name__}")


@asynccontextmanager
async def request(
    model: Any, chunk: Hashable, *, further: bool, estimate: float
) -> AsyncIterator[bool]:
    """Allow one request of *chunk* to *model*, or not. A *further* request reserves *estimate*
    first and settles with its cost after. Its attempts go to a meter of their own, so the job
    does not charge them again. A request that the block ends with an error keeps the estimate
    when its cost is not known."""
    state, call = _BATCH.get(), _PERSON.get()
    if call is not None and call.fault is not None:
        raise call.fault
    if state is None or call is None or (chunk not in call.closed and not further):
        yield True
        return
    own_cap = _OWN_CAPS.get(model, math.inf)
    closed = chunk in call.closed or call.reclaimed
    try:
        allowed = not closed and await _reserve_to_send(state, call.user_id, estimate, own_cap)
    except Exception as exc:  # noqa: BLE001 - a failed check must not spend
        logger.warn(f"[MemoryConsolidation] spend reservation failed: {type(exc).__name__}")
        call.fault = exc
        raise
    if not allowed:
        why = "its job was reclaimed" if call.reclaimed else "the daily cap allows none"
        logger.info(f"[memory] this chunk sends no further request, as {why}")
        call.closed.add(chunk)
        if not call.reclaimed and call.job_id is not None:
            state.capped.add(call.job_id)
        yield False
        return
    user_id = call.user_id
    meter, served = SpendMeter(), False
    try:
        with spend_meter_scope(meter):
            yield True
        served = True
    finally:
        delta = meter.charge(estimate, llm_served=served) - estimate
        if delta:
            await digest_spend.finish_despite_cancel(_settle(state, user_id, delta))


def refused(chunk: Hashable) -> bool:
    """Whether a further request of *chunk* was refused in this batch."""
    return (call := _PERSON.get()) is not None and chunk in call.closed


def reclaimed() -> bool:
    """Whether this digest call refuses its further requests because its job was reclaimed."""
    return (call := _PERSON.get()) is not None and call.reclaimed
