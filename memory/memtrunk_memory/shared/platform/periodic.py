"""Background-loop scaffold for memory/'s workers: a start function that joins any prior task's
cleanup before creating a new one, an infinite loop that sleeps an initial delay then ticks on a
settings-driven interval while swallowing per-iteration errors, and a stop function that cancels
the task and awaits its unwind.

``run_periodic`` records a per-label in-memory heartbeat around each tick and self-heals: any
BaseException from ``tick()`` except ``CancelledError`` is logged and swallowed so the loop keeps
running; ``CancelledError`` still propagates so ``stop_periodic`` cancels cleanly. A worker doing
long in-tick work restamps its heartbeat mid-tick via ``touch_heartbeat``, so tick DURATION and a
supervisor's stale window stay independent. A worker whose work can arrive out-of-band may pass an
optional ``wake`` Event, turning the fixed inter-tick sleep into a bounded interruptible wait.
The heartbeat's ``lastError`` holds only the exception TYPE name (safe by construction); the raw
message still reaches the logger, so no new secret surface is created.

Heartbeat state is read by a supervisor through ``snapshot_heartbeats``; persistence, alerting and
restart live in that supervisor, not here.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any
from weakref import WeakKeyDictionary

from .clock import now_iso
from .logs import logger

_heartbeats: dict[str, dict[str, Any]] = {}
_RESTART_STALL_TIMEOUT_SEC = 5.0
_restart_predecessors: WeakKeyDictionary[asyncio.Task[None], tuple[asyncio.Task[None], ...]] = (
    WeakKeyDictionary()
)


def _heartbeat(label: str) -> dict[str, Any]:
    """Return (creating if needed) the mutable heartbeat record for `label`."""
    hb = _heartbeats.get(label)
    if hb is None:
        stamp = now_iso()
        hb = {
            "workerName": label,
            "startedAt": stamp,
            "lastTickAt": None,
            "lastOkAt": None,
            "lastErrorAt": None,
            "lastError": None,
            "consecutiveFailures": 0,
            "itemsProcessed": 0,
            "intervalSec": None,
            "updatedAt": stamp,
        }
        _heartbeats[label] = hb
    return hb


def touch_heartbeat(label: str) -> None:
    """Restamp *label*'s ``lastTickAt`` mid-tick — a long tick that is still making progress is
    not a stalled one.

    ``run_periodic`` stamps ``lastTickAt`` once per tick, at its START, so a supervisor measures
    silence from then: a tick legitimately running longer than its stale window would get
    resurrected mid-flight and its in-flight work cancelled. A worker that reports progress
    restamps here instead and stays visibly alive for exactly as long as it keeps advancing.

    An unknown label is a no-op: the record is never CREATED here, because a heartbeat with no
    tick behind it would tell a supervisor a worker exists that never started.
    """
    if (hb := _heartbeats.get(label)) is not None:
        hb["lastTickAt"] = hb["updatedAt"] = now_iso()


async def _wait_next(iv: float, wake: asyncio.Event | None, min_gap: float) -> None:
    """The inter-tick wait: plain `asyncio.sleep(iv)`, or — given a *wake* Event —
    a sleep of at least *min_gap* that then returns as soon as the Event fires,
    still bounded above by *iv*.

    The Event is level-triggered and cleared only AFTER the wait returns, which is
    what makes a wake set DURING the preceding tick still count: it is observed here
    rather than swallowed, so the loop takes one more pass. For the same reason a
    burst of sets collapses into exactly ONE early pass — an Event carries no count.
    *min_gap* is the floor a wake may not shorten the wait past, so a steady stream
    of wakes speeds the loop up without collapsing it into back-to-back ticks.
    """
    if wake is None:
        await asyncio.sleep(iv)
        return
    floor = min(min_gap, iv)
    if floor > 0:
        await asyncio.sleep(floor)
    if (remaining := iv - floor) > 0:
        try:
            await asyncio.wait_for(wake.wait(), timeout=remaining)
        except TimeoutError:
            pass  # no wake arrived — the normal interval elapsed, tick on schedule
    wake.clear()


async def run_periodic(
    tick: Callable[[], Awaitable[Any]],
    interval: Callable[[], float],
    *,
    label: str,
    fail_verb: str = "sweep failed",
    initial_delay: float = 15.0,
    wake: asyncio.Event | None = None,
    wake_min_gap: float = 0.0,
) -> None:
    """Shared `_loop()` body: sleep `initial_delay`, then forever call `tick()`
    and sleep `interval()` — re-evaluated fresh every iteration, so a runtime
    settings change takes effect on the next tick without restarting the task.

    Records a per-`label` heartbeat around each tick and self-heals —
    any exception from `tick()` is logged as `[label] fail_verb: exc` and
    swallowed so the loop continues, INCLUDING a non-`Exception` `BaseException`
    (the crash class that used to kill the loop). `asyncio.CancelledError` is the
    one exception that propagates, so `stop_periodic` still stops the task. If
    `tick()` returns an int it accrues into the heartbeat's `itemsProcessed`.

    `wake` is an OPTIONAL Event a worker whose work can arrive out-of-band hands in
    so the inter-tick sleep becomes an interruptible bounded wait (see `_wait_next`):
    the tick then runs early on a wake and still runs on `interval()` without one.
    Absent — the default for every other worker on this scaffold — the wait is the
    same unconditional `asyncio.sleep(interval())` it has always been. Ticks never
    overlap either way: this loop is one sequential task, so a wake arriving mid-tick
    is only ever observed at the wait that follows it.
    """
    hb = _heartbeat(label)
    hb["startedAt"] = now_iso()
    await asyncio.sleep(initial_delay)
    while True:
        hb["lastTickAt"] = now_iso()
        try:
            result = await tick()
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit, GeneratorExit):
            raise
        except BaseException as exc:  # noqa: BLE001 — self-heal: a tick must never kill the loop
            hb["lastErrorAt"] = hb["updatedAt"] = now_iso()
            # Persist only the exception TYPE — safe by construction (a class name
            # can't embed a credential). The raw message still reaches logger.warn
            # below exactly as before, so deep debugging keeps the full text.
            hb["lastError"] = type(exc).__name__
            hb["consecutiveFailures"] += 1
            logger.warn(f"[{label}] {fail_verb}: {exc}", exc_info=True)
        else:
            hb["lastOkAt"] = hb["updatedAt"] = now_iso()
            hb["consecutiveFailures"] = 0
            if isinstance(result, int):
                hb["itemsProcessed"] += result
        # Read the cadence ONCE per iteration, after the tick — so a runtime
        # interval change takes effect on the next tick and a CancelledError skips
        # the read exactly as the original loop did (keeps intervalSec last-known).
        iv = interval()
        hb["intervalSec"] = iv
        await _wait_next(iv, wake, wake_min_gap)


async def _restart_after(
    predecessors: tuple[asyncio.Task[None], ...],
    loop: Coroutine[Any, Any, None],
    start_log: str,
) -> None:
    try:
        _, pending = await asyncio.wait(predecessors, timeout=_RESTART_STALL_TIMEOUT_SEC)
        if pending:
            logger.warn("Periodic restart stalled waiting for predecessor cleanup:", start_log)
            await asyncio.wait(pending)
        for task in predecessors:
            if not task.cancelled() and (failure := task.exception()) is not None:
                logger.warn("Periodic predecessor failed during restart:", type(failure).__name__)
        if current := asyncio.current_task():
            _restart_predecessors.pop(current, None)
        await loop
    finally:
        loop.close()


def start_periodic(
    task: asyncio.Task[None] | None, loop: Coroutine[Any, Any, None], *, start_log: str
) -> asyncio.Task[None]:
    """Cancel the previous worker and join its cleanup before running the replacement."""
    predecessors = tuple(
        prior
        for prior in ((task, *_restart_predecessors.get(task, ())) if task else ())
        if not prior.done() and not prior.get_loop().is_closed()
    )
    if any(prior.get_loop() is not asyncio.get_running_loop() for prior in predecessors):
        loop.close()
        raise RuntimeError("Cannot restart a periodic worker owned by a different event loop")
    if task is not None and task in predecessors and not task.cancelling():
        task.cancel()
    if predecessors:
        new_task = asyncio.create_task(_restart_after(predecessors, loop, start_log))
        # A restart may be cancelled before its wrapper ever enters its finally block.
        new_task.add_done_callback(lambda _: loop.close())
        _restart_predecessors[new_task] = predecessors
    else:
        new_task = asyncio.create_task(loop)
    logger.info(start_log)
    return new_task


async def stop_periodic(task: asyncio.Task[None] | None) -> None:
    """Shared `stop_x()` body: cancel `task` if still running and await its
    unwind before returning — unless `task` belongs to a different event loop
    than the one currently running (a test-harness-only artifact, e.g. a
    TestClient lifespan cycle whose anyio portal runs on its own loop; this
    can never happen in production, where the app has exactly one event loop
    for its entire process life). In that case the cancel is still requested,
    but awaiting it would raise `RuntimeError: ... attached to a different
    loop`, so we skip the await rather than crash — no worse than the
    pre-fix fire-and-forget behavior for that one anomalous case. The caller
    nulls its own module-level `_task` global after calling this.
    """
    if task is not None and not task.done():
        task.cancel()
        try:
            same_loop = asyncio.get_running_loop() is task.get_loop()
        except RuntimeError:
            same_loop = False
        if same_loop:
            with contextlib.suppress(asyncio.CancelledError):
                await task
    if task is not None:
        pending = [
            prior
            for prior in _restart_predecessors.get(task, ())
            if not prior.done() and prior.get_loop() is asyncio.get_running_loop()
        ]
        if pending:
            await asyncio.wait(pending)


async def await_pending_tasks(tasks: set[asyncio.Task[Any]]) -> None:
    """Await the in-flight write tasks in *tasks* that belong to the running loop.

    A task owned by another loop cannot be awaited from this one (`asyncio.gather` raises
    ValueError/RuntimeError "different loop"), and one failing drain poisons every later
    shutdown/teardown that reuses the set. Tasks on a CLOSED loop can never finish, so they
    are discarded; tasks on a still-live foreign loop are skipped but left in *tasks* — the
    set is their only strong reference. Exceptions are collected, not raised.
    """
    if not (snapshot := list(tasks)):
        return
    running = asyncio.get_running_loop()
    awaitable: list[asyncio.Task[Any]] = []
    for task in snapshot:
        if (owner := task.get_loop()) is running:
            awaitable.append(task)
        elif owner.is_closed():
            tasks.discard(task)
    if awaitable:
        await asyncio.gather(*awaitable, return_exceptions=True)


def snapshot_heartbeats() -> dict[str, dict[str, Any]]:
    """Shallow-copy every worker's current in-memory heartbeat. Copies each record so a
    concurrent tick mutation can't tear a read."""
    return {label: dict(hb) for label, hb in _heartbeats.items()}
