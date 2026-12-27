"""A context-local gate that the transports read directly before each model request.

A job opens ``scope`` with the read that allows its requests. A transport calls ``check``, or
``check_from_thread`` on a worker thread, directly before it sends. With no scope, both do
nothing, so a live request does not change. The first refusal latches, so no later request of the
scope leaves, also when the read would allow it again.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass

# The longest time that a worker thread waits for the read. Then it does not send.
THREAD_WAIT_SEC = 30.0


@dataclass(slots=True)
class SendGate:
    """The state of one scope. *read* raises when a request must not leave. *refuse* makes the
    error of a read that did not run. *sent* counts the reads that allowed a request."""

    read: Callable[[], Awaitable[None]]
    refuse: Callable[[Exception], Exception]
    loop: asyncio.AbstractEventLoop
    refusal: Exception | None = None
    sent: int = 0

    def latch(self, error: Exception) -> Exception:
        """Keep *error* as the refusal, or the refusal that is already kept."""
        if self.refusal is None:
            self.refusal = error
        return self.refusal


_GATE: ContextVar[SendGate | None] = ContextVar("memory_send_gate", default=None)


@asynccontextmanager
async def scope(
    read: Callable[[], Awaitable[None]], *, refuse: Callable[[Exception], Exception]
) -> AsyncIterator[SendGate]:
    """Gate the requests of this context with *read*.

    A refusal is the error of the whole scope, also when code inside caught or wrapped it. A
    cancel stays a cancel.
    """
    gate = SendGate(read, refuse, asyncio.get_running_loop())
    token = _GATE.set(gate)
    try:
        yield gate
    except Exception as exc:
        if gate.refusal is None or exc is gate.refusal:
            raise
        raise gate.refusal from exc
    else:
        if gate.refusal is not None:
            raise gate.refusal
    finally:
        _GATE.reset(token)


def raise_if_refused() -> None:
    """Raise the refusal of the scope of this context, if it has one."""
    if (gate := _GATE.get()) is not None and gate.refusal is not None:
        raise gate.refusal


async def _read(gate: SendGate) -> None:
    raise_if_refused()
    try:
        await gate.read()
    except Exception as exc:
        raise gate.latch(exc)
    # Another request of this scope can be refused while this read runs.
    raise_if_refused()
    gate.sent += 1


async def check() -> None:
    """Call directly before a request on the event loop. It raises when the request must not
    leave."""
    if (gate := _GATE.get()) is not None:
        await _read(gate)


def check_from_thread() -> None:
    """``check`` for a request on a worker thread. The read runs on the loop of the scope.

    A thread that runs an event loop does not wait, because the wait could block the loop that the
    read needs. It refuses, as does a read that does not end in ``THREAD_WAIT_SEC``.
    """
    if (gate := _GATE.get()) is None:
        return
    raise_if_refused()
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise gate.latch(gate.refuse(RuntimeError("a send check cannot block an event loop")))
    read = _read(gate)
    try:
        future = asyncio.run_coroutine_threadsafe(read, gate.loop)
    except RuntimeError as exc:
        read.close()
        raise gate.latch(gate.refuse(exc))
    try:
        future.result(THREAD_WAIT_SEC)
    except TimeoutError as exc:
        future.cancel()
        raise gate.latch(gate.refuse(exc))
