"""The line in which the items of a retention sweep wait, and the share of one turn.

One sweep has a budget of deleted rows and of time, so it can end before each item had a turn. So
the items wait in a line that the process keeps. A restart forgets it. The users with parked turns
have one line (``parked_expiry.py``), and the pairs of user and project have another one
(``scope_expiry.py``).
"""

from __future__ import annotations

import random
import time
from collections import deque
from collections.abc import Awaitable, Callable, Hashable, Mapping
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from sqlalchemy.ext.asyncio import AsyncSession

DeleteBatch = Callable[[AsyncSession], Awaitable[int]]
_Key = TypeVar("_Key", bound=Hashable)


@dataclass(slots=True)
class Share:
    """What one item may spend in one turn, before the next item runs: rows and time."""

    rows: int
    ends_at: float
    # The next batch runs also when the time of the turn or of the sweep has passed.
    owed: bool = False

    def allows_batch(self, limit: int) -> bool:
        """Whether the rows left hold a full batch of *limit* rows and the turn may start it."""
        return self.rows >= limit and (self.owed or time.monotonic() < self.ends_at)

    def spend(self, rows: int) -> None:
        self.rows -= rows
        self.owed = False


# Runs a batch statement in committed transactions while the budget of the sweep and the share
# last. It returns the rows deleted and whether the work is drained.
Drain = Callable[[DeleteBatch, Share], Awaitable[tuple[int, bool]]]


class SweepLine(Generic[_Key]):
    def __init__(self) -> None:
        self.random = random.Random()
        self.reset(restarted=True)

    def reset(self, *, restarted: bool = False) -> None:
        # By item: the number of the sweep in which it started to wait.
        self.waiting: dict[_Key, int] = {}
        # True until the first item of this process left the line.
        self.restarted = restarted

    def order(self, ranks: Mapping[_Key, Any], *, complete: bool = True) -> deque[_Key]:
        """The keys of *ranks* in the order of the sweep: by the number of the sweep in which each
        one started to wait, then by its rank. The first sweep of a process that takes an item
        orders equal numbers at random, so restarts do not give the same items each sweep.

        With *complete* the caller saw each item, so an item that is not in *ranks* leaves."""
        number = max(self.waiting.values(), default=0) + 1
        if complete:
            for key in self.waiting.keys() - ranks.keys():
                del self.waiting[key]
        for key in ranks:
            self.waiting.setdefault(key, number)
        at_random = self.restarted

        def place(key: _Key) -> tuple[int, float, Any]:
            chance = self.random.random() if at_random else 0.0
            return self.waiting[key], chance, ranks[key]

        return deque(sorted(ranks, key=place))

    def take(self, key: _Key) -> None:
        self.restarted = False
        self.waiting.pop(key, None)
