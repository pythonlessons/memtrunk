"""Statistics helpers that every benchmark folder shares. Standard library only."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

STAT_FIELDS = ("mean", "p50", "p90", "p95", "p99", "max")
PERCENTILES = {"p50": 50, "p90": 90, "p95": 95, "p99": 99}
WILSON_Z = 1.96
DIGITS = 6


def percentile(ordered: Sequence[float], percent: float) -> float:
    """The nearest-rank percentile of a sorted list: ``ordered[max(ceil(p / 100 * n) - 1, 0)]``."""
    return ordered[max(math.ceil(percent / 100 * len(ordered)) - 1, 0)]


def numbers(values: Iterable[Any]) -> list[float]:
    """The numeric values of an iterable. None, booleans and text are dropped."""
    return [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]


def scalar(value: Any, reason: str | None = None) -> dict[str, Any]:
    """A value that may be missing. A missing value always carries a reason."""
    if value is None:
        if not reason:
            raise ValueError("a null value needs a reason")
        return {"value": None, "nullReason": reason}
    return {"value": value, "nullReason": None}


def null_stat(reason: str) -> dict[str, Any]:
    return {"count": 0, **dict.fromkeys(STAT_FIELDS), "nullReason": reason, "approximate": False}


def stat(values: Iterable[Any], reason: str) -> dict[str, Any]:
    """The count, mean, percentiles and maximum of the numbers in ``values``.

    With no number, every field is null and ``reason`` says why."""
    ordered = sorted(numbers(values))
    if not ordered:
        return null_stat(reason)
    out: dict[str, Any] = {
        "count": len(ordered),
        "mean": round(sum(ordered) / len(ordered), DIGITS),
    }
    out |= {name: round(percentile(ordered, p), DIGITS) for name, p in PERCENTILES.items()}
    out["max"] = round(ordered[-1], DIGITS)
    return {
        "count": out["count"],
        **{f: out[f] for f in STAT_FIELDS},
        "nullReason": None,
        "approximate": False,
    }


HISTOGRAM_RATIO = 1.05
HISTOGRAM_FLOOR_MS = 0.01
HISTOGRAM_CEILING_MS = 100_000.0
SIGNIFICANT_FIGURES = 3


def bucket_index(
    value_ms: float, ratio: float = HISTOGRAM_RATIO, floor_ms: float = HISTOGRAM_FLOOR_MS
) -> int:
    """The bucket of a time in milliseconds: ``floor(log(value / floor) / log(ratio))``.

    A value below the floor or above the ceiling counts in the first or the last bucket. The
    buckets are 0 to 330 at most, so a histogram never holds more than 331 entries. A NaN is an
    error. The runner holds the same formula in ``histogram_bucket`` of ``_common.py``, because the
    package cannot import this folder. A test pins the two together."""
    if math.isnan(value_ms):
        raise ValueError("a time sample must be a number, not NaN")
    clipped = min(max(value_ms, floor_ms), HISTOGRAM_CEILING_MS)
    return int(math.log(clipped / floor_ms) / math.log(ratio))


def bucket_value(
    index: int, ratio: float = HISTOGRAM_RATIO, floor_ms: float = HISTOGRAM_FLOOR_MS
) -> float:
    """The geometric middle of a bucket. It is within half a ratio of any value in the bucket."""
    return floor_ms * ratio ** (index + 0.5)


def pool_histograms(histograms: Iterable[Mapping[str, int]]) -> dict[int, int]:
    """Add sparse histograms. A key is a bucket index as text, as in a JSON row."""
    pooled: dict[int, int] = {}
    for histogram in histograms:
        for key, count in histogram.items():
            pooled[int(key)] = pooled.get(int(key), 0) + int(count)
    return pooled


def histogram_percentile(
    pooled: Mapping[int, int],
    percent: float,
    ratio: float = HISTOGRAM_RATIO,
    floor_ms: float = HISTOGRAM_FLOOR_MS,
) -> float:
    """The nearest-rank percentile of a pooled histogram, as the middle of its bucket."""
    total = sum(pooled.values())
    rank = max(math.ceil(percent / 100 * total), 1)
    seen = 0
    for index in sorted(pooled):
        seen += pooled[index]
        if seen >= rank:
            return bucket_value(index, ratio, floor_ms)
    return bucket_value(max(pooled), ratio, floor_ms)


def merge_case_stats(
    cases: Sequence[Mapping[str, Any] | None],
    reason: str,
    histograms: Sequence[Mapping[str, int] | None] | None = None,
    *,
    ratio: float | None = None,
    floor_ms: float | None = None,
) -> dict[str, Any]:
    """Combine the stat figures of several cases when the samples are gone.

    The count adds up, the mean is weighted by the count and the maximum is the largest one. These
    are exact. The percentiles are exact for one case. For several cases they come from the pooled
    log-bucket histograms and are approximate, with a bucket resolution of 5 percent. Without a
    histogram in every case they are null with a reason."""
    pairs = list(zip(cases, histograms or [None] * len(cases), strict=True))
    parts = [(c, h) for c, h in pairs if c and c.get("count")]
    if not parts:
        return null_stat(reason)
    if len(parts) == 1:
        only = parts[0][0]
        return {
            "count": only["count"],
            **{f: only.get(f) for f in STAT_FIELDS},
            "nullReason": None,
            "approximate": False,
        }
    count = sum(int(c["count"]) for c, _ in parts)
    mean = round(sum(float(c["mean"]) * int(c["count"]) for c, _ in parts) / count, DIGITS)
    top = round(max(float(c["max"]) for c, _ in parts), DIGITS)
    out: dict[str, Any] = {"count": count, "mean": mean, **dict.fromkeys(PERCENTILES), "max": top}
    out["approximate"] = False
    if ratio and floor_ms and all(h for _, h in parts):
        pooled = pool_histograms([h for _, h in parts if h])
        for name, percent in PERCENTILES.items():
            value = min(histogram_percentile(pooled, percent, ratio, floor_ms), top)
            out[name] = min(float(f"{value:.{SIGNIFICANT_FIGURES}g}"), top)
        out["nullReason"] = None
        out["approximate"] = True
    else:
        out["nullReason"] = (
            "percentiles of several cases cannot be combined: a case has no histogram"
        )
    return {
        "count": out["count"],
        **{f: out[f] for f in STAT_FIELDS},
        "nullReason": out["nullReason"],
        "approximate": out["approximate"],
    }


def wilson(correct: int, total: int, z: float = WILSON_Z) -> tuple[float, float]:
    """The Wilson score interval of a share, as shares between 0 and 1."""
    if total == 0:
        return 0.0, 0.0
    share = correct / total
    scale = 1 + z * z / total
    centre = (share + z * z / (2 * total)) / scale
    spread = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / scale
    return centre - spread, centre + spread


def is_stat(node: Any) -> bool:
    return isinstance(node, Mapping) and {"count", "p50", "p99", "max", "nullReason"} <= node.keys()


def is_scalar(node: Any) -> bool:
    return isinstance(node, Mapping) and node.keys() == {"value", "nullReason"}


def selection_subset(manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    """The per-bucket sample of a run: the size of each bucket and the seed, or None."""
    selection = manifest.get("selection") or {}
    if not (per_type := selection.get("per_bucket")):
        return None
    return {"per_type": per_type, "seed": selection.get("seed")}


def partial_label(manifest: Mapping[str, Any]) -> str | None:
    """The label of a partial run, or None: the shards and the questions that the run holds."""
    if not (missing := manifest.get("missing_shards")):
        return None
    present = manifest["shards"] - len(missing)
    return (
        f"{present} of {manifest['shards']} shards, "
        f"{manifest['questions']} of {manifest['planned_questions']} questions"
    )


def partial_notice(label: str) -> str:
    """The header line of RESULTS.md for a partial run."""
    return f"- Partial run: {label}. The questions of the missing shards are not in it.\n"
