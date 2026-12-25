"""The normal expiry of the retention sweep, one pair of user and project after the other.

In active-days mode each pair has its own cutoff. One sweep has a budget of deleted rows and of
time, so it can end before each pair had a turn. So the pairs wait in a line (``sweep_line.py``).
The sweep takes them by the number of the sweep in which they started to wait, then by their oldest
cutoff. A pair leaves the line when the sweep takes it, also when its delete then fails. A pair
that the cutoff read does not return leaves the line.

A turn of a pair deletes at most ``_PAIR_BATCHES`` full batches of rows. It starts no batch
``_PAIR_SECONDS`` seconds after it began, except its first one. A pair that is not done goes to the
end of the list of this sweep. A failed delete ends the turn of that pair, and the other pairs go
on. After ``_FAILURES_IN_A_ROW`` failed pairs in a row the sweep takes no more pairs.

A pair is taken only while the budget of its part holds one more batch. Its first batch then runs,
also when the time ends in between. No read runs between the two, so a slow read takes no turn from
a taken pair. The read of the cutoffs runs before the first pair and has only the statement
timeout. A sweep whose read uses its whole time takes no pair.

In calendar-days mode one statement serves all rows. So the normal part is then one item, which
waits in no line.

**The bound.** Take a line of N pairs, and sweeps that each take at least m pairs from it, with m
at least 1. The cutoff read of each of these sweeps must return the pair. Then a sweep takes the
pair within ceil(N / m) sweeps. The first sweep of a process that takes a pair orders the line at
random. With a restart before each sweep there is no fixed bound.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from functools import partial
from typing import Final, Protocol, TypeVar

from ..shared.platform.logs import logger
from .sweep_line import DeleteBatch, Drain, Share, SweepLine

# What one pair may delete and how long it may take, before the next pair runs.
_PAIR_BATCHES: Final = 10
_PAIR_SECONDS: Final = 10.0
# A database that is down fails each delete, and each one can wait for the statement timeout.
_FAILURES_IN_A_ROW: Final = 5
# A user and a project of that user, or None for the turns with no project.
Pair = tuple[str, str | None]
_line: SweepLine[Pair] = SweepLine()


def reset_for_testing(*, restarted: bool = False) -> None:
    _line.reset(restarted=restarted)


def waiting() -> set[Pair]:
    """The pairs that wait for a turn."""
    return set(_line.waiting)


class NormalExpiry:
    """The work of the normal expiry in one sweep: the items that are not done. Each error of a
    failed delete goes to *errors*, and the caller raises it."""

    def __init__(
        self, items: Iterable[tuple[Pair | None, DeleteBatch]], errors: list[Exception]
    ) -> None:
        self._items = deque(items)
        self._errors = errors
        self._failures_in_a_row = 0
        self._failed_once = False
        self.deleted = 0

    @property
    def done(self) -> bool:
        """Whether each item had its whole delete work."""
        return not (self._items or self._failed_once)

    async def run(self, drain: Drain, lasts: Callable[[], bool], limit: int) -> bool:
        """Give the items a turn while *lasts* says that the budget holds one more batch of *limit*
        rows. Return False when the budget ended and an item is not done. A later run goes on with
        those items."""
        while self._items and self._failures_in_a_row < _FAILURES_IN_A_ROW:
            if not lasts():
                return False
            pair, batch = self._items.popleft()
            if pair is not None:
                _line.take(pair)
            share = Share(_PAIR_BATCHES * limit, time.monotonic() + _PAIR_SECONDS, owed=True)
            try:
                deleted, drained = await drain(batch, share)
            except Exception as exc:  # noqa: BLE001 - the other pairs go on
                self._failed(exc)
                continue
            self._failures_in_a_row = 0
            self.deleted += deleted
            if not drained:
                self._items.append((pair, batch))
        return True

    def _failed(self, exc: Exception) -> None:
        """One line for each sweep, with no text of the error."""
        if not self._failures_in_a_row:
            kind = type(exc).__name__
            logger.warn(f"[MemoryEnrichment] expired turns kept, delete failed: {kind}")
        self._failures_in_a_row += 1
        self._failed_once = True
        self._errors.append(exc)


class Budget(Protocol):
    """What a part of a sweep may still spend: rows and time."""

    rows: int

    def allows_batch(self) -> bool: ...


_Part = TypeVar("_Part", bound=Budget)


async def in_steps(
    normal: NormalExpiry,
    drain: Callable[..., Awaitable[tuple[int, bool]]],
    budget: _Part,
    *,
    half: _Part | None,
    parked: Callable[..., Awaitable[tuple[int, bool]]] | None,
    limit: int,
) -> tuple[int, bool]:
    """Run the normal expiry and the parked turns of one sweep. Return the rows deleted and
    whether no work is left.

    With *parked* there are three steps. The normal expiry runs on *half*, which holds at most
    half of *budget*. The parked turns run on what is left. Then the normal expiry goes on with
    what the parked turns left. So each kind of work gets a part of the sweep, and no budget is
    lost. With no *parked* the normal expiry has all of *budget*. *drain* takes the budget, the
    batch statement and the share. The parked turns learn whether the normal expiry is done, so
    that they take no session in which it has a turn left (``parked_expiry.py``)."""
    deleted, parked_drained = 0, True
    if parked is not None and half is not None:
        granted = half.rows
        await normal.run(partial(drain, half), half.allows_batch, limit)
        budget.rows -= granted - half.rows
        deleted, parked_drained = await parked(
            drain=partial(drain, budget), lasts=budget.allows_batch, normal_done=normal.done
        )
    drained = await normal.run(partial(drain, budget), budget.allows_batch, limit)
    return deleted + normal.deleted, drained and parked_drained


def of_pairs(
    cutoffs: Iterable[tuple[str, str | None, str]],
    delete: Callable[..., Awaitable[int]],
    errors: list[Exception],
) -> NormalExpiry:
    """The pairs of *cutoffs* in the order of the line. *delete* is a batch statement that takes
    the pair and its cutoff."""
    cutoff_of = {(user_id, project): cutoff for user_id, project, cutoff in cutoffs}
    ranks = {pair: (cutoff, pair[0], pair[1] or "") for pair, cutoff in cutoff_of.items()}
    items = (
        (pair, partial(delete, user_id=pair[0], project=pair[1], cutoff_iso=cutoff_of[pair]))
        for pair in _line.order(ranks)
    )
    return NormalExpiry(items, errors)


def of_one_statement(batch: DeleteBatch, errors: list[Exception]) -> NormalExpiry:
    """The one statement of calendar-days mode. No pair waits in that mode."""
    _line.order({})
    return NormalExpiry([(None, batch)], errors)
