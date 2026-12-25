"""The wait for a place counts against the maximum time of a recall, at any speed of the runner.

The test moves the clock of the event loop past ``memoryRecallMaxMs`` only after the recall waits
for its place. So the work before the wait cannot end the limit.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import pytest

from memtrunk_memory.shared import recall_timing
from tests.test_recall_limits import EMPTY_RESULTS, NO_WRITES, _warnings, _writes
from tests.test_recall_places import (
    CALLS,
    _all_free,
    _all_places_taken,
    _ledger,  # noqa: F401 - an autouse fixture
    _until,
    _waiting,
)
from tests.test_recall_timing_line import (
    ENTRY_IDS,
    _flags,
    _only_line,
    _providers,  # noqa: F401 - an autouse fixture
    open_gates,  # noqa: F401 - a fixture
    store,  # noqa: F401 - a fixture
)


@pytest.mark.parametrize(("label", "call"), CALLS, ids=ENTRY_IDS)
async def test_the_wait_counts_against_the_maximum_time(
    store: None,  # noqa: F811
    label: str,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    loop = asyncio.get_running_loop()
    loop_time, skip, clock = loop.time, 0.0, 0.0
    monkeypatch.setattr(loop, "time", lambda: loop_time() + skip)
    monkeypatch.setattr(recall_timing, "time", SimpleNamespace(perf_counter=lambda: clock))

    # The maximum time is longer than the guard of ``_until``, so it cannot end before the wait.
    async with _all_places_taken(monkeypatch, wait_ms=60_000, max_ms=30_000):
        task = asyncio.create_task(call())
        await _until(lambda: _waiting() == ["u1"])
        # Past the maximum time, and before the wait limit and the deadline of the caller.
        clock, skip = 7.0, 31.0
        result = await asyncio.wait_for(task, 20)
        assert _waiting() == []

    assert EMPTY_RESULTS[label](result)
    fields = _only_line(caplog)[1]
    assert _flags(fields) == (0, 1, 0) and fields["busy"] == 0
    assert fields["place_wait_ms"] == 7000
    assert _warnings(caplog) == ["[memory] recall shed: exceeded 30000ms deadline"]
    assert await _writes() == NO_WRITES
    assert _all_free()
