"""The places of the recalls that search at the same time in one process.

``memoryRecallMaxConcurrent`` sets the number of places. At 0, no recall takes a place. A free place
goes to the waiting person with the fewest running recalls. Between equal persons, the recall that
waited longest goes first. The state belongs to one process and one event loop.

A recall holds no database connection while it waits, because it waits before its first statement.
A wait that is cancelled leaves no place taken.
"""

from __future__ import annotations

import asyncio
import functools
from collections import Counter
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar, cast

from . import recall_limits, recall_timing

_AsyncFunc = TypeVar("_AsyncFunc", bound=Callable[..., Coroutine[Any, Any, Any]])

# The running recalls of each person, and the waiting recalls in the order of their arrival. The
# future of a waiting recall gets a result when the recall gets its place.
_running: Counter[str] = Counter()
_waiting: list[tuple[str, asyncio.Future[None]]] = []
_asker: ContextVar[str | None] = ContextVar("recall_asker", default=None)


@contextmanager
def asked_by(person: str) -> Iterator[None]:
    """Count the recalls of this block for *person*, also when they read the rows of another."""
    token = _asker.set(person)
    try:
        yield
    finally:
        _asker.reset(token)


def _grant() -> None:
    """Give each free place to a waiting recall. The limit is read again each time."""
    limit = recall_limits.recall_max_concurrent()
    while _waiting and (limit == 0 or _running.total() < limit):
        # ``min`` keeps the first of equal entries, which is the oldest one.
        entry = min(_waiting, key=lambda waiting: _running[waiting[0]])
        _waiting.remove(entry)
        owner, place = entry
        _running[owner] += 1
        place.set_result(None)


def _leave(entry: tuple[str, asyncio.Future[None]]) -> None:
    owner, place = entry
    # A done future means that the recall got its place, also when it never resumed.
    if place.done():
        _running[owner] -= 1
        if not _running[owner]:
            del _running[owner]
    else:
        _waiting.remove(entry)
    _grant()


@asynccontextmanager
async def recall_place(owner: str) -> AsyncIterator[None]:
    """Hold one place for a recall of *owner* while the block runs.

    Raise ``recall_limits.NoRecallPlace`` when ``memoryRecallMaxWaitMs`` ends before a place is free.
    """
    if recall_limits.recall_max_concurrent() == 0:
        yield
        return
    entry = (_asker.get() or owner, asyncio.get_running_loop().create_future())
    _waiting.append(entry)
    try:
        _grant()
        if not (place := entry[1]).done():
            wait_ms = recall_limits.recall_max_wait_ms()
            with recall_timing.stage(recall_timing.PLACE_WAIT):
                # ``wait`` leaves the future open at the limit and at a cancel.
                await asyncio.wait((place,), timeout=wait_ms / 1000 if wait_ms else None)
            if not place.done():
                raise recall_limits.NoRecallPlace(wait_ms)
        yield
    finally:
        _leave(entry)


def _placed(search: _AsyncFunc) -> _AsyncFunc:
    """Run each call of *search* in a place of its person. An empty query takes none.

    A list in ``user_id`` holds the asking person first, then the other members of a share pool.
    """

    @functools.wraps(search)
    async def run(sm: Any, *, user_id: str | list[str], query: str, **kwargs: Any) -> Any:
        if not query or not query.strip():
            return await search(sm, user_id=user_id, query=query, **kwargs)
        owner = user_id if isinstance(user_id, str) else next(iter(user_id), "")
        async with recall_place(owner):
            return await search(sm, user_id=user_id, query=query, **kwargs)

    return cast(_AsyncFunc, run)


def limited_search(search: _AsyncFunc) -> _AsyncFunc:
    """*search* with a place of its person, under the maximum time and the timing line.

    The place is inside the maximum time, so the wait counts against it.
    """
    return recall_limits.limited("recall", lambda **_: [])(_placed(search))


def reset_for_testing() -> None:
    _running.clear()
    _waiting.clear()
