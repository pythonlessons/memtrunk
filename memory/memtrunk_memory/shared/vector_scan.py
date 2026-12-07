"""Exact top-k cosine scan over the vectors of a SQLite query.

``scan_top_k`` reads rows in batches, scores each batch in a worker thread and keeps only the best
``limit`` hits. Memory use stays flat as the table grows, and the event loop keeps running while a
batch is scored. Nothing is cached between calls: a row that another process wrote a moment ago is
scored by the next scan.

A stored vector is float32 bytes of unit length (``shared/vector_codec.py``) or, in an older row,
JSON text. The query vector is scaled to unit length once, so a score is a dot product and equals
the cosine. A row that cannot be compared is skipped: its width differs from the query, its value
is no vector, or its score is not finite.

Two scorers give the same results. The standard-library scorer works everywhere. The NumPy scorer
joins each batch into one matrix and scores it with a single matrix product. It is used when
NumPy imports, which holds for an install of the root package. ``memtrunk-memory`` alone does not
depend on NumPy. Equal scores in the chunk leg order by the position of the best chunk, and NumPy
can differ by one ulp for identical rows, so under NumPy a tie may not keep the scan order.
"""

from __future__ import annotations

import asyncio
import heapq
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import itemgetter
from typing import Any, Protocol

from .platform.logs import logger
from .vector_codec import (
    FLOAT32_BYTES,
    decode_json_vector,
    float32_view,
    pack_vector,
    unit_vector,
)

_SKIPPED = -math.inf
_STDLIB_BATCH = 5_000
_NUMPY_BATCH = 20_000

ScanHit = tuple[int, float, tuple[Any, ...]]


class RowSource(Protocol):
    """The part of an ``AsyncResult`` that the scan uses."""

    async def fetchmany(self, size: int, /) -> Sequence[Sequence[Any]]: ...

    async def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class Scorer:
    """Scores a batch of stored vectors against a unit-length query, one float per row.

    A row that cannot be compared scores ``-inf``.
    """

    name: str
    batch_size: int
    score: Callable[[Sequence[float], Sequence[Any]], list[float]]


def _blob_of(value: Any) -> bytes | memoryview | None:
    """The float32 bytes of a stored value, or None when it is no vector.

    JSON text from an older row goes through the same scaling and rounding as a write, so the
    same vector scores alike in either form.
    """
    if isinstance(value, str):
        try:
            return pack_vector(decode_json_vector(value))
        except (ValueError, OverflowError):
            return None
    return value if isinstance(value, bytes | memoryview) else None


def _score_stdlib(query: Sequence[float], stored: Sequence[Any]) -> list[float]:
    width = len(query)
    scores = []
    for value in stored:
        blob = _blob_of(value)
        score = (
            math.sumprod(query, float32_view(blob))
            if blob is not None and len(blob) == FLOAT32_BYTES * width
            else _SKIPPED
        )
        scores.append(score if math.isfinite(score) else _SKIPPED)
    return scores


STDLIB_SCORER = Scorer("stdlib", _STDLIB_BATCH, _score_stdlib)


def _numpy_scorer() -> Scorer | None:
    try:
        # NumPy is optional: only the root install gets it, through its embedding dependency.
        import numpy as np  # noqa: PLC0415 - optional heavy dependency
    except ImportError:
        return None
    except RuntimeError as exc:
        logger.warn(f"NumPy failed to import ({type(exc).__name__}). The stdlib scorer is used.")
        return None

    def score(query: Sequence[float], stored: Sequence[Any]) -> list[float]:
        width = len(query)
        blobs = [_blob_of(value) for value in stored]
        rows = [
            (i, blob)
            for i, blob in enumerate(blobs)
            if blob is not None and len(blob) == FLOAT32_BYTES * width
        ]
        comparable = [i for i, _ in rows]
        if not comparable:
            return [_SKIPPED] * len(blobs)
        matrix = np.frombuffer(b"".join(blob for _, blob in rows), dtype="<f4")
        with np.errstate(all="ignore"):
            sims = matrix.reshape(len(comparable), width) @ np.asarray(query, dtype="<f4")
        sims[~np.isfinite(sims)] = _SKIPPED
        if len(comparable) == len(blobs):
            return sims.tolist()
        scores = [_SKIPPED] * len(blobs)
        for position, sim in zip(comparable, sims.tolist(), strict=True):
            scores[position] = sim
        return scores

    return Scorer("numpy", _NUMPY_BATCH, score)


_scorer: Scorer | None = None
_scorer_lock = threading.Lock()


def active_scorer() -> Scorer:
    """The NumPy scorer when NumPy imports, else the standard-library scorer. Chosen once."""
    global _scorer
    with _scorer_lock:
        if _scorer is None:
            _scorer = _numpy_scorer() or STDLIB_SCORER
            logger.debug(f"SQLite vector scan scores with the {_scorer.name} scorer")
        return _scorer


def _best_in_batch(
    scores: list[float], batch: Sequence[Sequence[Any]], limit: int, unique: bool
) -> list[ScanHit]:
    """The best *limit* comparable rows of one batch, best first. Equal scores keep row order."""
    if unique:
        seen: set[int] = set()
        picked: list[int] = []
        for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
            if scores[i] == _SKIPPED or len(picked) == limit:
                break
            if (key := batch[i][0]) not in seen:
                seen.add(key)
                picked.append(i)
    else:
        ranked = heapq.nlargest(limit, range(len(scores)), key=scores.__getitem__)
        picked = [i for i in ranked if scores[i] != _SKIPPED]
    return [(batch[i][0], scores[i], tuple(batch[i][2:])) for i in picked]


def _merge(best: list[ScanHit], found: list[ScanHit], limit: int, unique: bool) -> list[ScanHit]:
    """The best *limit* of two hit lists. With *unique* a key keeps its highest score only."""
    pool = best + found
    if unique:
        top: dict[int, ScanHit] = {}
        for hit in pool:
            if hit[0] not in top or hit[1] > top[hit[0]][1]:
                top[hit[0]] = hit
        pool = list(top.values())
    return heapq.nlargest(limit, pool, key=itemgetter(1))


def _score_batch(
    scorer: Scorer,
    query: Sequence[float],
    batch: Sequence[Sequence[Any]],
    best: list[ScanHit],
    limit: int,
    unique: bool,
) -> list[ScanHit]:
    scores = scorer.score(query, [row[1] for row in batch])
    return _merge(best, _best_in_batch(scores, batch, limit, unique), limit, unique)


async def scan_top_k(
    rows: RowSource,
    query: Sequence[float],
    limit: int,
    *,
    unique: bool = False,
    scorer: Scorer | None = None,
) -> list[ScanHit]:
    """The *limit* best ``(key, cosine, extra columns)`` hits of *rows*, best first.

    Each row is ``(key, stored vector, *extra columns)``. With *unique*, rows that share a key
    collapse to the best one, as the chunks of one memory do. Equal scores keep the row order.
    The source is closed when the scan ends.
    """
    if limit <= 0:
        await rows.close()
        return []
    unit = unit_vector(query)
    if (chosen := scorer or _scorer) is None:
        chosen = await asyncio.to_thread(active_scorer)
    best: list[ScanHit] = []
    try:
        while batch := await rows.fetchmany(chosen.batch_size):
            best = await asyncio.to_thread(_score_batch, chosen, unit, batch, best, limit, unique)
    finally:
        await rows.close()
    return best
