"""Greedy near-duplicate drop over the final ordered recall rows.

Pure, no I/O, no logging and no settings read. The caller supplies the rows in final order, the
stored vector of each row and the cosine threshold, and decides whether to call at all. The step
is class-blind: it looks only at vectors, never at a row's tier or class. It uses ``math.sumprod``
so the package needs no numeric library.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

# The cosine of two identical vectors can land a few ulps under 1.0. This keeps a threshold of
# 1.0 (and any exact-boundary threshold) inclusive.
_COSINE_TOLERANCE = 1e-9

_Unit = tuple[float, ...]


def _unit(vector: Sequence[float] | None) -> _Unit | None:
    """The unit-length copy of *vector*, or None when it is absent, zero or not finite."""
    if vector is None:
        return None
    values = tuple(map(float, vector))
    norm = math.hypot(*values)
    return tuple(value / norm for value in values) if math.isfinite(norm) and norm > 0.0 else None


def _closest_kept(unit: _Unit, kept: list[tuple[int, _Unit]]) -> tuple[int, float] | None:
    """The kept row with the highest cosine to *unit*, ignoring vectors of another length."""
    best: tuple[int, float] | None = None
    for kept_id, kept_unit in kept:
        if len(kept_unit) != len(unit):
            continue
        if (cosine := math.sumprod(unit, kept_unit)) > (best[1] if best else -math.inf):
            best = (kept_id, cosine)
    return best


def drop_near_duplicates(
    rows: list[dict[str, Any]], vectors: Mapping[int, Sequence[float]], *, threshold: float
) -> tuple[list[dict[str, Any]], list[tuple[int, int, float]]]:
    """Drop each row whose cosine to an already kept row is at or above *threshold*.

    Returns the surviving rows in their original order and a ``(dropped_id, kept_id, cosine)``
    record per drop, in drop order, where ``kept_id`` is the kept row with the highest cosine.
    A row with no vector, or a zero-norm vector, is kept and never blocks a later row.
    """
    kept_rows: list[dict[str, Any]] = []
    kept: list[tuple[int, _Unit]] = []
    dropped: list[tuple[int, int, float]] = []
    for row in rows:
        row_id = row["id"]
        if (unit := _unit(vectors.get(row_id))) is None:
            kept_rows.append(row)
            continue
        if (match := _closest_kept(unit, kept)) and match[1] >= threshold - _COSINE_TOLERANCE:
            dropped.append((row_id, match[0], round(match[1], 6)))
            continue
        kept_rows.append(row)
        kept.append((row_id, unit))
    return kept_rows, dropped
