"""The send gate alone: the latch, the scope exit and the check from a worker thread."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator

import pytest

from memtrunk_memory.shared import send_gate


class Refused(Exception):
    """The refusal of a read that did not run. It holds the reason."""


class Off(Exception):
    """The read says that no request may leave."""


class Read:
    """A read that raises each error of *errors* in turn, and then allows."""

    def __init__(self, *errors: Exception) -> None:
        self.errors = list(errors)
        self.calls = 0

    async def __call__(self) -> None:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)


def scope(read: Read):
    return send_gate.scope(read, refuse=Refused)


@contextlib.asynccontextmanager
async def refused(read: Read) -> AsyncIterator[send_gate.SendGate]:
    """A scope that must end with its refusal."""
    with pytest.raises(Off):
        async with scope(read) as gate:
            yield gate


async def test_with_no_scope_each_check_does_nothing():
    await send_gate.check()
    send_gate.check_from_thread()
    await asyncio.to_thread(send_gate.check_from_thread)
    send_gate.raise_if_refused()


async def test_each_allowed_request_reads_and_counts():
    read = Read()

    async with scope(read) as gate:
        await send_gate.check()
        await asyncio.to_thread(send_gate.check_from_thread)

    assert (read.calls, gate.sent, gate.refusal) == (2, 2, None)


async def test_the_scope_ends_with_its_context():
    read = Read()
    async with scope(read):
        pass

    await send_gate.check()

    assert read.calls == 0


async def test_a_refusal_latches_and_reads_no_more():
    off = Off()
    read = Read(off)

    async with refused(read) as gate:
        for _ in range(2):
            with pytest.raises(Off) as raised:
                await send_gate.check()
            assert raised.value is off
        with pytest.raises(Off):
            await asyncio.to_thread(send_gate.check_from_thread)
        with pytest.raises(Off):
            send_gate.raise_if_refused()

    assert (read.calls, gate.sent) == (1, 0)


async def test_a_request_whose_read_ran_during_a_refusal_does_not_leave():
    waiting, go_on = asyncio.Event(), asyncio.Event()
    calls = 0

    async def read() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            waiting.set()
            await go_on.wait()
            return
        raise Off

    with pytest.raises(Off):
        async with send_gate.scope(read, refuse=Refused) as gate:
            first = asyncio.create_task(send_gate.check())
            await asyncio.wait_for(waiting.wait(), timeout=5)
            with pytest.raises(Off):
                await send_gate.check()
            go_on.set()
            with pytest.raises(Off):
                await first

    assert gate.sent == 0


async def test_a_swallowed_refusal_is_the_error_of_the_scope():
    async with refused(Read(Off())):
        with contextlib.suppress(Off):
            await send_gate.check()


async def test_a_wrapped_refusal_is_the_error_of_the_scope():
    async with refused(Read(Off())):
        try:
            await send_gate.check()
        except Off as exc:
            raise RuntimeError("wrapped") from exc


async def test_a_cancel_after_a_refusal_stays_a_cancel():
    with pytest.raises(asyncio.CancelledError):
        async with scope(Read(Off())):
            with contextlib.suppress(Off):
                await send_gate.check()
            raise asyncio.CancelledError


async def test_an_error_with_no_refusal_passes_unchanged():
    with pytest.raises(RuntimeError, match="other"):
        async with scope(Read()):
            await send_gate.check()
            raise RuntimeError("other")


async def test_a_thread_read_that_does_not_end_refuses(monkeypatch):
    monkeypatch.setattr(send_gate, "THREAD_WAIT_SEC", 0.05)
    release = asyncio.Event()

    async def read() -> None:
        await release.wait()

    with pytest.raises(Refused) as raised:
        async with send_gate.scope(read, refuse=Refused):
            try:
                await asyncio.wait_for(asyncio.to_thread(send_gate.check_from_thread), timeout=0.6)
            finally:
                release.set()

    assert isinstance(raised.value.args[0], TimeoutError)


async def test_a_thread_that_runs_the_loop_refuses_at_once(monkeypatch):
    # Without the refusal, the wait blocks the loop until this limit.
    monkeypatch.setattr(send_gate, "THREAD_WAIT_SEC", 0.05)
    read = Read()

    with pytest.raises(Refused) as raised:
        async with scope(read):
            send_gate.check_from_thread()

    assert isinstance(raised.value.args[0], RuntimeError)
    assert read.calls == 0


async def test_a_scope_whose_loop_is_closed_refuses():
    read = Read()
    closed = asyncio.new_event_loop()
    closed.close()

    with pytest.raises(Refused):
        async with scope(read) as gate:
            gate.loop = closed
            await asyncio.to_thread(send_gate.check_from_thread)

    assert read.calls == 0
