"""Monotonic per-user recall totals: the denominator behind the probable-miss count.

The ring buffers of ``recall_metrics`` hold at most 100 recalls and 50 misses, so they cannot give
a rate. This module counts every recall and every probable miss of one user without a limit. A
count is two integer additions on the hot path and no I/O.

The totals are per user and per process. ``totals`` adds the unflushed counts of this process to
the value that the caller read from the database.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..shared.platform.clock import now_iso


@dataclass(slots=True)
class _Delta:
    """The counts of one user that this process has not written to the database yet."""

    since: str
    recalls: int = 0
    misses: int = 0


_pending: dict[str, _Delta] = {}


def _delta(user_id: str) -> _Delta:
    if (delta := _pending.get(user_id)) is None:
        _pending[user_id] = delta = _Delta(since=now_iso())
    return delta


def count_recall(user_id: str) -> None:
    """Count one recall of *user_id* that ran the recall pipeline."""
    _delta(user_id).recalls += 1


def count_probable_miss(user_id: str) -> None:
    """Count one probable retrieval miss of *user_id*."""
    _delta(user_id).misses += 1


def totals(user_id: str) -> dict[str, Any]:
    """The totals fields of one recall-metrics snapshot.

    ``totalsSince`` is None while nothing has been counted for *user_id*.
    """
    delta = _pending.get(user_id)
    return {
        "totalRecalls": delta.recalls if delta else 0,
        "totalProbableMisses": delta.misses if delta else 0,
        "totalsSince": delta.since if delta else None,
    }


def reset_for_testing() -> None:
    _pending.clear()
