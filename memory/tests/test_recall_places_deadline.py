"""The wait for a place counts against the deadline of the caller, at any speed of the runner.

Each test moves the clock of the event loop only after the recall waits for its place. So the work
before the wait cannot end the deadline.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.shared import recall_timing
from tests.test_recall_limits import LEDGER, NO_WRITES, _warnings, _writes
from tests.test_recall_places import (
    _all_free,
    _all_places_taken,
    _ledger,  # noqa: F401 - an autouse fixture
    _until,
    _waiting,
)
from tests.test_recall_timing_line import (
    _block,
    _flags,
    _only_line,
    _providers,  # noqa: F401 - an autouse fixture
    open_gates,  # noqa: F401 - a fixture
    store,  # noqa: F401 - a fixture
)


async def test_the_wait_counts_against_the_deadline_of_the_caller(
    store: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    loop = asyncio.get_running_loop()
    loop_time, skip, clock = loop.time, 0.0, 0.0
    monkeypatch.setattr(loop, "time", lambda: loop_time() + skip)
    monkeypatch.setattr(recall_timing, "time", SimpleNamespace(perf_counter=lambda: clock))
    shed: list[bool] = []

    # The deadline of the caller is longer than the guard of ``_until``, so it cannot end before
    # the wait.
    async with _all_places_taken(monkeypatch, wait_ms=60_000, max_ms=45_000):
        call = _block(deadline_ms=30_000, on_shed=lambda: shed.append(True), **LEDGER)
        task = asyncio.create_task(call)
        await _until(lambda: _waiting() == ["u1"])
        # Past the deadline of the caller, and before the wait limit and the maximum time.
        clock, skip = 7.0, 31.0
        assert await asyncio.wait_for(task, 20) is None
        assert _waiting() == []

    assert shed == [True]
    fields = _only_line(caplog)[1]
    assert _flags(fields) == (0, 1, 0) and fields["busy"] == 0
    assert fields["place_wait_ms"] == 7000
    assert _warnings(caplog) == ["[memory] recall shed: exceeded 30000ms deadline"]
    assert await _writes() == NO_WRITES
    assert _all_free()


async def test_a_search_after_the_wait_gets_only_the_time_that_is_left(
    store: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    loop = asyncio.get_running_loop()
    loop_time, skip = loop.time, 0.0
    monkeypatch.setattr(loop, "time", lambda: loop_time() + skip)
    started, stopped = asyncio.Event(), asyncio.Event()

    async def search(*_args: Any, **_kwargs: Any) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr(recall_mod, "_recall_candidates", search)
    shed: list[bool] = []

    async with _all_places_taken(monkeypatch):
        task = asyncio.create_task(_block(deadline_ms=60_000, on_shed=lambda: shed.append(True)))
        await _until(lambda: _waiting() == ["u1"])
        # Half of the deadline of the caller passes while the recall waits. The half that is left
        # is longer than the guard of ``_until``.
        skip = 30.0

    try:
        await _until(started.is_set)
        # Past the deadline of the caller. A full deadline from the start of the search ends later.
        skip = 61.0
        # This guard ends before that later time, so a new full deadline cannot end inside it.
        done, _ = await asyncio.wait({task}, timeout=10)
        assert task in done, "the search got more than the time that was left"
        assert await task is None
        assert stopped.is_set() and shed == [True]
        assert _all_free()
        assert _flags(_only_line(caplog)[1]) == (0, 1, 0)
        assert _warnings(caplog) == ["[memory] recall shed: exceeded 60000ms deadline"]
    finally:
        task.cancel()
        await asyncio.wait({task}, timeout=10)
