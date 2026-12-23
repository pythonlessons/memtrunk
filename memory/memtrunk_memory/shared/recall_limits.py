"""The limits of the work of one recall.

Each resolver reads the admin value first and the env value of ``MemorySettings`` second. Each
default sets no limit.

``within_recall_time`` is the one time limit of a recall. Each entry point that has a timing line
runs its work through it. The outer call holds the timer, so a ``recall()`` inside it starts no
second timer. ``asyncio.timeout`` runs the work in the task of the caller, so the work keeps its
context variables.

The outermost call also ends a recall that got no place in time (``recall_places``). Each call
inside it, also in a child task, lets ``NoRecallPlace`` pass.
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Awaitable, Callable, Coroutine
from contextvars import ContextVar
from typing import Any, TypeVar, cast

from . import recall_timing
from .platform.logs import logger
from .runtime_config import bool_setting, get_settings, optional_int_setting
from .settings_recall_limits import (
    MAX_LEXICAL_ROWS,
    MAX_LEXICAL_TERMS,
    MAX_RECALL_CONCURRENT,
    MAX_RECALL_MS,
    MAX_RECALL_WAIT_MS,
)

_T = TypeVar("_T")
_AsyncFunc = TypeVar("_AsyncFunc", bound=Callable[..., Coroutine[Any, Any, Any]])

# The task that already runs under a limit. A task that starts inside it copies the context, but it
# is not under that timer, so a recall of its own gets its own limit.
_timed_task: ContextVar[asyncio.Task[Any] | None] = ContextVar("recall_timed_task", default=None)


class NoRecallPlace(BaseException):
    """A recall got no place in time.

    It is no ``Exception``, so no fail-open handler reads it as a search that found nothing. A
    ``recall()`` inside an entry point must not run in an ``asyncio.TaskGroup`` or in a ``gather``
    with ``return_exceptions=True``. The outermost call does not look into their results.
    """

    def __init__(self, wait_ms: int) -> None:
        super().__init__(wait_ms)
        self.wait_ms = wait_ms


class _Request:
    """The outermost call of a request. ``open`` is False after that call returned."""

    open = True


_request: ContextVar[_Request | None] = ContextVar("recall_request", default=None)


def recall_max_ms() -> int:
    """The longest time of one recall in milliseconds; 0 sets no limit."""
    return optional_int_setting(
        "memoryRecallMaxMs",
        env_default=get_settings().memory_recall_max_ms,
        lo=0,
        hi=MAX_RECALL_MS,
    )


def recall_stop_on_disconnect() -> bool:
    """Whether the service cancels a recall or a hop when its client closes the connection."""
    return bool_setting(
        "memoryRecallStopOnDisconnect", default=get_settings().memory_recall_stop_on_disconnect
    )


def lexical_max_terms() -> int:
    """The most words of a PostgreSQL lexical query; 0 sets no cap."""
    return optional_int_setting(
        "memoryLexicalMaxTerms",
        env_default=get_settings().memory_lexical_max_terms,
        lo=0,
        hi=MAX_LEXICAL_TERMS,
    )


def lexical_max_rows() -> int:
    """The most matching rows that the PostgreSQL lexical search ranks; 0 sets no cap."""
    return optional_int_setting(
        "memoryLexicalMaxRows",
        env_default=get_settings().memory_lexical_max_rows,
        lo=0,
        hi=MAX_LEXICAL_ROWS,
    )


def recall_max_concurrent() -> int:
    """The most recalls that search at the same time in one process; 0 sets no limit."""
    return optional_int_setting(
        "memoryRecallMaxConcurrent",
        env_default=get_settings().memory_recall_max_concurrent,
        lo=0,
        hi=MAX_RECALL_CONCURRENT,
    )


def recall_max_wait_ms() -> int:
    """The longest wait of a recall for a place in milliseconds; 0 sets no limit."""
    return optional_int_setting(
        "memoryRecallMaxWaitMs",
        env_default=get_settings().memory_recall_max_wait_ms,
        lo=0,
        hi=MAX_RECALL_WAIT_MS,
    )


async def within_recall_time(
    work: Callable[[], Awaitable[_T]], on_limit: Callable[[], _T], *, caller_ms: int = 0
) -> _T:
    """``_within_time``, and the one place where a recall with no place in time ends.

    The outermost call logs one warning, sets the busy flag of the timing line and returns
    ``on_limit()``.
    """
    if (outer := _request.get()) is not None and outer.open:
        return await _within_time(work, on_limit, caller_ms)
    request = _Request()
    token = _request.set(request)
    try:
        return await _within_time(work, on_limit, caller_ms)
    except NoRecallPlace as none:
        recall_timing.mark_outcome(busy=True)
        logger.warn(f"[memory] recall shed: got no place in {none.wait_ms}ms")
        return on_limit()
    finally:
        request.open = False
        _request.reset(token)


async def _within_time(
    work: Callable[[], Awaitable[_T]], on_limit: Callable[[], _T], caller_ms: int
) -> _T:
    """Await *work* within the smaller positive value of *caller_ms* and ``memoryRecallMaxMs``.

    When the limit ends the work, set the deadline flag of the timing line, log one warning and
    return ``on_limit()``. A ``TimeoutError`` that the work raises itself is not a limit and goes
    to the caller. With a positive *caller_ms*, each ``TimeoutError`` counts as that deadline.
    """
    task = asyncio.current_task()
    max_ms = 0 if _timed_task.get() is task else recall_max_ms()
    if not (limits := [ms for ms in (caller_ms, max_ms) if ms > 0]):
        return await work()
    limit_ms = min(limits)
    token = _timed_task.set(task)
    try:
        async with asyncio.timeout(limit_ms / 1000) as timer:
            return await work()
    except TimeoutError:
        if not (timer.expired() or caller_ms > 0):
            raise
    finally:
        _timed_task.reset(token)
    recall_timing.mark_outcome(deadline=True)
    logger.warn(f"[memory] recall shed: exceeded {limit_ms}ms deadline")
    return on_limit()


def limited(
    entry: recall_timing.Entry, on_limit: Callable[..., Any]
) -> Callable[[_AsyncFunc], _AsyncFunc]:
    """``recall_timing.lined`` for a function that also stops at ``memoryRecallMaxMs``.
    *on_limit* gets the keyword arguments of the call and returns the result at the limit."""

    def decorate(func: _AsyncFunc) -> _AsyncFunc:
        @functools.wraps(func)
        async def run(*args: Any, **kwargs: Any) -> Any:
            return await within_recall_time(
                lambda: func(*args, **kwargs), lambda: on_limit(**kwargs)
            )

        return recall_timing.lined(entry)(cast(_AsyncFunc, run))

    return decorate
