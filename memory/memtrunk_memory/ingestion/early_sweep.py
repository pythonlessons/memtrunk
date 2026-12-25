"""An early next sweep, when a retention sweep ends at its budget with work left.

The normal retention sweep runs every ``memorySweepEveryNTicks`` ticks. A sweep that ends at its
budget also plans an early one, ``EARLY_SECONDS`` seconds after its end. The first tick after that
time runs it, unless a normal sweep comes first. So a normal interval that is shorter gives no early
sweep. An early sweep runs only the live memory part, not the archive sweep and not the inbox sweep.

Early sweeps go on while work is left, and only for one of two reasons. The last one deleted rows.
Or it took some of the users and pairs that waited after the last normal sweep, and others of them
still wait. So early sweeps that delete nothing end: there are no more of them in a row than users
and pairs that waited.

The plan is in the memory of the process. A restart starts with the normal interval.
"""

from __future__ import annotations

import time
from collections.abc import Hashable, Set
from typing import Final

EARLY_SECONDS: Final = 300.0
_due_at: float | None = None
# The users and pairs that waited after the last normal sweep and had no turn since.
_owed: set[Hashable] = set()


def reset_for_testing() -> None:
    global _due_at, _owed
    _due_at, _owed = None, set()


def due() -> bool:
    return _due_at is not None and time.monotonic() >= _due_at


def started() -> None:
    """A sweep starts, so the plan of the sweep before it ends. A sweep that raises before it
    calls ``finished`` plans nothing."""
    global _due_at
    _due_at = None


def finished(*, early: bool, waiting: Set[Hashable], work_left: bool, deleted: int) -> None:
    """Plan the next early sweep, if one is due. *waiting* holds the users and pairs that had no
    turn. *work_left* says that the sweep ended at its budget."""
    global _due_at, _owed
    if early:
        still = _owed & waiting
        go_on = deleted > 0 or 0 < len(still) < len(_owed)
    else:
        still, go_on = set(waiting), True
    _owed = still
    if work_left and go_on:
        _due_at = time.monotonic() + EARLY_SECONDS
