"""The in-block near-duplicate drop as run on the delivery rows, and the record it leaves.

The caller hands in the final delivery rows before packing. The step makes one bounded lookup of
the stored vectors, drops the near duplicates and returns the kept rows with a content-free
record for the injection event. Any failure keeps every row and records a closed skip reason. No
exception reaches the caller.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..retrieval.inblock_dedup import drop_near_duplicates
from ..retrieval.recall import fetch_owner_vectors
from ..shared.extensions import InblockDrop
from ..shared.platform.logs import logger
from ..shared.runtime_config import inblock_dedup_threshold

INBLOCK_VECTOR_TIMEOUT_S = 0.5
MIN_ROWS = 2
RECORD_VERSION = 1
REASON_FETCH_FAILED = "vector_fetch_failed"
REASON_FETCH_TIMEOUT = "vector_fetch_timeout"
REASON_DEDUP_FAILED = "dedup_failed"

_warned_reasons: set[str] = set()


@dataclass(frozen=True, slots=True)
class InblockDedupResult:
    rows: list[dict[str, Any]]
    record: dict[str, Any] | None
    drops: tuple[InblockDrop, ...] = ()


def _skipped(
    rows: list[dict[str, Any]], threshold: float, reason: str, exc: Exception
) -> InblockDedupResult:
    if reason not in _warned_reasons:
        _warned_reasons.add(reason)
        logger.warn(f"[memory] in-block dedup skipped: {reason} ({type(exc).__name__})")
    return InblockDedupResult(rows, {"v": RECORD_VERSION, "t": threshold, "skipped": reason})


async def _vectors_for(
    rows: list[dict[str, Any]],
    get_sessionmaker: Callable[[], async_sessionmaker[AsyncSession]],
    user_id: str | list[str],
) -> dict[int, Sequence[float]]:
    fetched = await asyncio.wait_for(
        fetch_owner_vectors(get_sessionmaker(), user_id=user_id, ids=[row["id"] for row in rows]),
        INBLOCK_VECTOR_TIMEOUT_S,
    )
    return dict(fetched or {})


async def apply_inblock_dedup(
    rows: list[dict[str, Any]],
    *,
    get_sessionmaker: Callable[[], async_sessionmaker[AsyncSession]],
    user_id: str | list[str],
) -> InblockDedupResult:
    """Kept rows plus the event record, or *rows* and a null record when the step is off."""
    if (threshold := inblock_dedup_threshold()) <= 0.0 or len(rows) < MIN_ROWS:
        return InblockDedupResult(rows, None)
    try:
        vectors = await _vectors_for(rows, get_sessionmaker, user_id)
    except TimeoutError as exc:
        return _skipped(rows, threshold, REASON_FETCH_TIMEOUT, exc)
    except Exception as exc:  # fail-open: the step is fail-open, every row is kept
        return _skipped(rows, threshold, REASON_FETCH_FAILED, exc)
    try:
        kept, dropped = drop_near_duplicates(rows, vectors, threshold=threshold)
    except Exception as exc:  # fail-open: the step is fail-open, every row is kept
        return _skipped(rows, threshold, REASON_DEDUP_FAILED, exc)
    by_id = {row["id"]: row for row in rows}
    drops = tuple(
        InblockDrop(by_id[row_id], kept_id, cosine) for row_id, kept_id, cosine in dropped
    )
    return InblockDedupResult(
        kept,
        {
            "v": RECORD_VERSION,
            "t": threshold,
            "dropped": [list(entry) for entry in dropped],
            "droppedContentChars": sum(len(str(drop.row.get("content") or "")) for drop in drops),
            "vectorsMissing": sum(row["id"] not in vectors for row in rows),
        },
        drops,
    )
