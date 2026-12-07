"""The recall pool must have no live thread after the reset that the autouse fixture runs.

The recall hook shuts the pool down without waiting. The async shutdown clears the module
reference first. The reset in ``conftest.py`` then finds no pool and joins no thread. So a pool
thread that still exits is visible to the fixture assertion.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import pytest

from memtrunk_memory.shared import _recall_executor
from memtrunk_memory.shared._recall_executor import (
    ashutdown_recall_executor,
    get_recall_executor,
    reset_recall_executor_for_testing,
)

ITERATIONS = 50
TASK_SECONDS = 0.05


def _recall_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("memtrunk-recall")]


async def _shutdown_without_waiting() -> None:
    await ashutdown_recall_executor(wait=False)


async def _shutdown_with_a_timed_out_wait() -> None:
    await ashutdown_recall_executor(wait=True)


SHUTDOWN_PATHS: dict[str, Callable[[], object]] = {
    "hook_without_waiting": _shutdown_without_waiting,
    "bounded_wait_that_times_out": _shutdown_with_a_timed_out_wait,
}


def _start_task(kind: str) -> None:
    executor = get_recall_executor()
    if kind == "idle_after_task":
        executor.submit(int).result()
        return
    started = threading.Event()

    def sleep_a_little() -> None:
        started.set()
        time.sleep(TASK_SECONDS)

    executor.submit(sleep_a_little)
    assert started.wait(5)


@pytest.mark.parametrize("task", ["idle_after_task", "running_task"])
@pytest.mark.parametrize("path", list(SHUTDOWN_PATHS))
async def test_the_reset_leaves_no_recall_thread_after_the_shutdown(
    path: str, task: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_recall_executor, "effective_embedder_timeout_sec", lambda: 0.0)
    try:
        for _ in range(ITERATIONS):
            _start_task(task)
            await SHUTDOWN_PATHS[path]()
            reset_recall_executor_for_testing()
            assert not [t.name for t in _recall_threads()]
    finally:
        for thread in _recall_threads():
            thread.join(5)
