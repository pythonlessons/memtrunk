"""The claim owner of a consolidation tick, the progress channel of one in-flight item, and the two
ways it can be cut short.

``consolidation`` claims jobs in the name of ``claim_owner`` and builds one ``_ItemProgress`` for
each claimed job. The digest reports each completed unit of work to it.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
from collections.abc import AsyncIterator, Mapping
from contextvars import ContextVar
from typing import Any
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.platform.clock import now_iso
from ..shared.platform.logs import logger
from ..shared.platform.periodic import touch_heartbeat

# The instance tag of this process. A claim owner, persisted in ConsolidationJob.claimedBy, is this
# tag alone, or this tag plus a run part inside ``claim_run``. It names no single claim. The
# complete, release, fail and heartbeat of a job match it together with claimedAt.
_INSTANCE_TAG = f"{socket.gethostname()}:{os.getpid()}"
# A task copies the context at its creation, so each tick that a run starts claims as that run.
_CLAIM_OWNER: ContextVar[str] = ContextVar("consolidation_claim_owner", default=_INSTANCE_TAG)

# Heartbeat write cadence ceiling: at most one persisted progress row UPDATE per
# item per this many seconds (the effective throttle is min(this, stall/3), so a tight
# stall window still gets three writes inside it). A long map-reduce must not mean one
# UPDATE per chunk, and the reaper only needs freshness within its 2x-stall cutoff.
_PROGRESS_WRITE_MAX_INTERVAL_SEC = 30.0

# The run_periodic label this worker ticks under — shared with touch_heartbeat so a
# progressing item keeps the watchdog's view of this worker fresh.
_WORKER_LABEL = "MemoryConsolidation"


def claim_owner() -> str:
    """The name that a claim of the current context records in ``claimedBy``."""
    return _CLAIM_OWNER.get()


@contextlib.asynccontextmanager
async def claim_run(sm: async_sessionmaker[AsyncSession]) -> AsyncIterator[None]:
    """Give the claims of this block an owner of their own. At the end, hand every job that this
    owner still holds back to the queue. A tick that a time limit cancels leaves the jobs that it
    claimed but never started, and their lease would hide them from the next run. A tick beside
    the block, in the same process, keeps its claims."""
    from ..repositories import consolidation_jobs  # noqa: PLC0415

    owner = f"{_INSTANCE_TAG}:{uuid4().hex}"
    token = _CLAIM_OWNER.set(owner)
    try:
        yield
    finally:
        _CLAIM_OWNER.reset(token)
        await consolidation_jobs.release_claimed_by(sm, owner, now_iso=now_iso())


class _ItemStalled(Exception):
    """The in-flight item published no progress for ``consolidationStallTimeoutSec`` and was
    cancelled. Private, and raised ONLY at our own cancellation site, so the
    digest-pass classifier keys on it by exact type — never a broad predicate that could mask a
    genuine bug."""


class _ItemCeilingExceeded(Exception):
    """The in-flight item kept publishing progress but ran past
    ``consolidationItemDeadlineMaxSec`` — the absolute backstop for a pathological item that
    trickles forever. A genuine failure, not a defer: no legitimate session
    reaches it."""


class _ItemProgress:
    """One in-flight item's progress channel — what replaced a guessed wall-clock
    per-item deadline with an actual liveness signal.

    Every completed unit of work reports here (a map-phase chunk digest returning, each of
    ``_digest_and_store``'s step boundaries), and each report does four things:

    1. REARMS the item's stall deadline, so an item is only ever cancelled for making no
       progress — never for being large. This is the whole mechanism: a very large
       session (a long map-reduce of many sequential LLM rounds) is always advancing and
       merely slow, while a wedged item stops advancing within seconds.
    2. Counts the unit (diagnostics for the admin view).
    3. Refreshes the PERSISTED heartbeat so the cross-process reaper can tell "still
       advancing" from "died", THROTTLED to at most one write per
       ``min(_PROGRESS_WRITE_MAX_INTERVAL_SEC, stall/3)`` seconds, and FAIL-OPEN: any error
       is logged at debug and swallowed (the heartbeat contract — a settings/DB
       hiccup must never kill an item, let alone the tick).
    4. Restamps this worker's in-memory tick heartbeat, so a progressing worker is
       never resurrected mid-item by the watchdog for running longer than its tick interval.

    The persisted write always uses ``upsert_progress``'s OWN short session — NEVER the
    digest transaction, whose entire point is to stay uncommitted until the end. A
    heartbeat enrolled there would be invisible to the reaper exactly while it is needed,
    and would vanish on the very rollback it exists to explain. It writes only for the claim of
    *job*, and it never waits for the job row, which that transaction updates.
    """

    def __init__(
        self,
        sm: async_sessionmaker[AsyncSession],
        *,
        job: Mapping[str, Any],
        stall_sec: float,
        deadline: asyncio.Timeout,
    ) -> None:
        self._sm = sm
        self._job = job
        self._stall_sec = stall_sec
        self._deadline = deadline
        self._write_interval = min(_PROGRESS_WRITE_MAX_INTERVAL_SEC, stall_sec / 3.0)
        self._units = 0
        self._last_write = float("-inf")
        self._warned = False

    async def start(self, phase: str) -> None:
        """Publish the ``units=0`` row at item start, unthrottled. Its existence is what
        tells the reaper this claim is held by a heartbeat-capable worker at all: until it
        lands, the claim is judged on the conservative legacy ``claimedAt`` lease."""
        await self._persist(phase)

    async def report(self, phase: str) -> None:
        """Announce ONE completed unit of work — the four effects in the class docstring."""
        self._units += 1
        # reschedule() RAISES once the deadline has already fired, which a unit completing
        # in the same scheduler pass as the stall cancellation reaches. Swallow it: the
        # cancellation still lands and must be classified as the stall it is, not as a bare
        # RuntimeError attributed to a unit that actually succeeded.
        with contextlib.suppress(RuntimeError):
            self._deadline.reschedule(asyncio.get_running_loop().time() + self._stall_sec)
        touch_heartbeat(_WORKER_LABEL)
        if asyncio.get_running_loop().time() - self._last_write >= self._write_interval:
            await self._persist(phase)

    async def _persist(self, phase: str) -> None:
        from ..repositories import consolidation_jobs  # noqa: PLC0415

        # Stamped BEFORE the await, and on failure too: a slow write must not let the next
        # report through immediately, and a broken DB must not be hammered per unit.
        self._last_write = asyncio.get_running_loop().time()
        try:
            await consolidation_jobs.upsert_progress(
                self._sm,
                self._job,
                phase=phase,
                units=self._units,
                now=now_iso(),
            )
        except Exception as exc:  # noqa: BLE001 — best-effort heartbeat, never break the item
            # The FIRST failure per item is a WARN, every later one DEBUG. Fail-open is the
            # heartbeat contract and stays, but silence is no longer acceptable: this row now
            # CARRIES the anti-double-claim guarantee. An item whose progress row
            # never lands falls onto the legacy no-heartbeat lease, and the ceiling (2400s)
            # can outlive that lease (900s) — where the old wall-clock deadline
            # structurally could not — so a live claim gets reclaimed mid-digest and a second
            # worker re-digests the same session at full LLM cost. Only the first, so a
            # persistently broken DB cannot emit one line per unit of work. TYPE name only,
            # never the message (a credential can appear mid-string).
            emit = logger.debug if self._warned else logger.warn
            self._warned = True
            emit(
                f"[MemoryConsolidation] progress heartbeat failed for job={self._job['id']}: "
                f"{type(exc).__name__}"
            )
