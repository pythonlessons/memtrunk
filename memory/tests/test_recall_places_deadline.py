"""The wait for a place counts against the deadline of the caller, at any speed of the runner.

The test moves the clock of the event loop past the deadline of the caller only after the recall
waits for its place. So the work before the wait cannot end the deadline.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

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
