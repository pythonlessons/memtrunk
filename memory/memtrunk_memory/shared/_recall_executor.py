"""Dedicated thread pool for memory embed/rerank hops.

Python's default ThreadPoolExecutor -- used implicitly by every bare
asyncio.to_thread(...) call -- is sized min(32, cpu_count + 4), which is 6
threads on a 2-vCPU host. That pool is shared indiscriminately
with the host application's argon2 password hashing and /responses + /codex request-body
decompression, so a stalled embedder call (bounded by
memory_embedder_timeout_sec, up to 30s) can occupy every one of its threads and
starve login and proxying, not just recall/enrichment. This module gives the
embed/rerank hops their own bounded pool so a stuck embedder can only ever
starve itself.

Lazily created (a process that never calls recall()/rerank()/embed_documents()
never spins up any threads) and shut down once from the app lifespan.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

from . import recall_timing
from .platform.logs import logger
from .runtime_config import effective_embedder_timeout_sec, get_settings

_T = TypeVar("_T")

_THREAD_NAME_PREFIX = "memtrunk-recall"

_executor: ThreadPoolExecutor | None = None


def get_recall_executor() -> ThreadPoolExecutor:
    """Get-or-create the dedicated embed/rerank pool. Never returns None."""
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(
            max_workers=get_settings().memory_recall_executor_workers,
            thread_name_prefix=_THREAD_NAME_PREFIX,
        )
    return _executor


async def run_on_recall_executor(func: Callable[..., _T], /, *args: Any, **kwargs: Any) -> _T:
    """asyncio.to_thread, but on the dedicated recall/rerank pool instead of the
    default executor -- keeps a stalled embed/rerank call from starving argon2
    login or /responses+/codex body decompression, which share the default pool."""
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    func_call = functools.partial(ctx.run, func, *args, **kwargs)
    with recall_timing.queue_wait(func_call) as timed_call:
        return await loop.run_in_executor(get_recall_executor(), timed_call)


def shutdown_recall_executor() -> None:
    """Shut down the pool at lifespan exit. Safe no-op if never created."""
    global _executor
    if _executor is not None:
        _executor.shutdown(wait=True)
        _executor = None


async def ashutdown_recall_executor(*, wait: bool = True) -> None:
    """Bounded async shutdown for the app lifespan -- runs AFTER the
    lifespan's buffered-data flush block, not before (see the host application's shutdown
    sequence): this pool is a resource to dispose, like the DB engine, not a
    producer to drain first. Safe no-op if the pool was never created.

    Clears the module-global reference before awaiting the shutdown, so a slow
    shutdown can never race a fresh get_recall_executor() call into reusing the
    executor mid-teardown -- there's nothing left in the lifespan to schedule
    new recall work this late anyway.

    Bounded at 2x the effective memoryEmbedderTimeoutSec: every task queued on this pool is
    itself bounded by that timeout (the embed/rerank HTTP call), so 2x covers the
    one task already in flight plus whatever was already queued behind it --
    executor.shutdown() flips the pool's "reject new submissions" flag
    immediately, before blocking, so the queue can only shrink from here. A
    thread still stuck past that bound is violating its own timeout contract;
    log and move on rather than let one wedged thread hold up the rest of
    teardown (dispose_engine() runs right after this) and ultimately risk the
    container's SIGKILL (docker-compose.yml stop_grace_period=330s /
    __main__.py timeout_graceful_shutdown=300s).

    ``wait=False`` is for a short-lived command that must exit at its own deadline: it drops
    the queued calls and returns at once, and a call already running keeps its thread."""
    global _executor
    executor, _executor = _executor, None
    if executor is None:
        return
    if not wait:
        executor.shutdown(wait=False, cancel_futures=True)
        return
    timeout = effective_embedder_timeout_sec() * 2
    try:
        await asyncio.wait_for(asyncio.to_thread(executor.shutdown, wait=True), timeout=timeout)
    except TimeoutError:  # py3.11+: asyncio.TimeoutError IS the builtin TimeoutError
        logger.warn(
            f"Recall executor shutdown exceeded {timeout}s; a pool thread outlived "
            "its own embedder timeout -- continuing teardown without waiting further"
        )


def recall_threads_still_running(grace_sec: float) -> bool:
    """True when a pool thread is still alive *grace_sec* after a non-waiting shutdown. A thread
    that sits idle then exits at once. A thread in an embed call stays until that call returns.
    CPython joins every pool thread when the interpreter exits, so such a thread holds the
    process until its HTTP timeout."""
    threads = [t for t in threading.enumerate() if t.name.startswith(_THREAD_NAME_PREFIX)]
    end = time.monotonic() + grace_sec
    for thread in threads:
        thread.join(max(0.0, end - time.monotonic()))
    return any(thread.is_alive() for thread in threads)


def reset_recall_executor_for_testing() -> None:
    """Force the next get_recall_executor() call to create a fresh pool -- lets
    tests assert on saturation/isolation without leaking threads across tests."""
    shutdown_recall_executor()
    # The hook's wait=False shutdown clears _executor, so the reset must join the threads by name.
    end = time.monotonic() + 5.0
    for thread in threading.enumerate():
        if thread.name.startswith(_THREAD_NAME_PREFIX):
            thread.join(max(0.0, end - time.monotonic()))


__all__ = [
    "get_recall_executor",
    "run_on_recall_executor",
    "shutdown_recall_executor",
    "ashutdown_recall_executor",
    "reset_recall_executor_for_testing",
]
