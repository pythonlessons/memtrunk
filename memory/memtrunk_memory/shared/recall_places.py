"""The places of the recalls that search at the same time in one process.

``memoryRecallMaxConcurrent`` sets the number of places. At 0, no recall takes a place. A free place
goes to the waiting person with the fewest running recalls. Between equal persons, the one who
waited longest goes first. The wait of a person starts again when one of their recalls ends, so a
long queue of one person does not hold back the others. The state belongs to one process and one
event loop.

A recall holds no database connection while it waits, because it waits before its first statement.
A wait that is cancelled leaves no place taken.
"""

from __future__ import annotations

import asyncio
import functools
import itertools
from collections import Counter
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypeVar, cast

from . import recall_limits, recall_timing

_AsyncFunc = TypeVar("_AsyncFunc", bound=Callable[..., Coroutine[Any, Any, Any]])


@dataclass(eq=False, slots=True)
class _Entry:
    """One recall that waits for a place or has one. ``place`` gets a result with the place."""

    owner: str
    place: asyncio.Future[None]
    arrived: int


# The running recalls of each person, and the waiting recalls in the order of their arrival.
_running: Counter[str] = Counter()
_waiting: list[_Entry] = []
# One count for arrivals and ends, and the last end of each person who still has a recall here.
_events = itertools.count()
_last_end: dict[str, int] = {}
_asker: ContextVar[str | None] = ContextVar("recall_asker", default=None)


@contextmanager
def asked_by(person: str) -> Iterator[None]:
    """Count the recalls of this block for *person*, also when they read the rows of another."""
    token = _asker.set(person)
    try:
        yield
    finally:
        _asker.reset(token)


def _turn(entry: _Entry) -> tuple[int, int]:
    """The rank of a waiting recall. The lowest one goes first, and the oldest of equal ones."""
    return _running[entry.owner], max(entry.arrived, _last_end.get(entry.owner, 0))


def _grant() -> None:
    """Give each free place to a waiting recall. The limit is read again each time."""
    limit = recall_limits.recall_max_concurrent()
    while _waiting and (limit == 0 or _running.total() < limit):
        entry = min(_waiting, key=_turn)
        _waiting.remove(entry)
        _running[entry.owner] += 1
        entry.place.set_result(None)


def _leave(entry: _Entry) -> None:
    owner = entry.owner
    # A done future means that the recall got its place, also when it never resumed.
    if entry.place.done():
        _last_end[owner] = next(_events)
        _running[owner] -= 1
        if not _running[owner]:
            del _running[owner]
    else:
        _waiting.remove(entry)
    if owner not in _running and all(waiting.owner != owner for waiting in _waiting):
        _last_end.pop(owner, None)
    _grant()


@asynccontextmanager
async def recall_place(owner: str) -> AsyncIterator[None]:
    """Hold one place for a recall of *owner* while the block runs.

    Raise ``recall_limits.NoRecallPlace`` when ``memoryRecallMaxWaitMs`` ends before a place is free.
    """
    if recall_limits.recall_max_concurrent() == 0:
        if _waiting:  # the limit went to 0 while recalls waited
            _grant()
        yield
        return
    place = asyncio.get_running_loop().create_future()
    entry = _Entry(_asker.get() or owner, place, next(_events))
    _waiting.append(entry)
    try:
        _grant()
        if not place.done():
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
    _last_end.clear()
