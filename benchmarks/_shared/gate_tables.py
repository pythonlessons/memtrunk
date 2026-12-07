"""Generated tables of what the recall gate did, computed from the committed question rows.

Every number comes from ``questions.jsonl`` of a committed result and from ``metrics.json``. The
module reads the delivery fields of the rows: the pool, the kept count, the delivered count and
ids, the characters and tokens of the reader prompt, and the gold counts. It needs no file that is
not committed. The renderers take a spec and a context from ``history_tables``.

Standard library only.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import bench_stats as stats
import tables

Rows = Mapping[str, Mapping[str, Any]]
ALL = "All questions"
OUTCOMES = ("gained", "lost", "both right", "both wrong")
KEPT_BUCKETS = (("0", 0, 0), ("1 to 4", 1, 4), ("5 to 9", 5, 9), ("10 or more", 10, 10**9))


def percentile(values: Sequence[float], p: int) -> float:
    """The nearest-rank percentile: the sorted value at rank ``ceil(n * p / 100)``."""
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * p / 100) - 1]


def spread(values: Sequence[float]) -> str:
    """The mean, the median and the 95th percentile of a count, as one cell."""
    mean = sum(values) / len(values)
    return f"{mean:.1f} / {percentile(values, 50):,g} / {percentile(values, 95):,g}"


def mean_text(values: Sequence[float]) -> str:
    return f"{sum(values) / len(values):,.1f}"


def share(count: int, total: int) -> str:
    return f"{count:,} ({count / total * 100:.1f}%)"


def groups(rows: Rows, categories: Sequence[str]) -> list[tuple[str, list[str]]]:
    """The ids of all questions and of each category that has a question, in profile order."""
    found = [(ALL, list(rows))]
    for category in categories:
        if ids := [q for q, r in rows.items() if r["category"] == category]:
            found.append((category, ids))
    return found


def size_table(spec: Mapping[str, Any], ctx: Any) -> str:
    rows = ctx.rows(spec["on"])
    header = ["Category", "Questions", "Pool rows", "Kept rows", "Delivered rows"]
    body = [
        [
            name,
            f"{len(ids):,}",
            *(spread([rows[q][f] for q in ids]) for f in ("pool", "kept", "delivered")),
        ]
        for name, ids in groups(rows, ctx.profile.categories)
    ]
    return tables.table(header, body)


def reader_table(spec: Mapping[str, Any], ctx: Any) -> str:
    on, off = ctx.rows(spec["on"]), ctx.rows(spec["off"])
    header = [
        "Category", "Questions", "Gate on: reader characters, mean", "Gate on: reader prompt tokens, mean",
        "Gate off: reader characters, mean", "Gate off: reader prompt tokens, mean",
        "Prompt tokens, gate off / gate on",
    ]  # fmt: skip
    body = []
    for name, ids in groups(on, ctx.profile.categories):
        chars_on, chars_off = (
            [on[q]["reader_chars"] for q in ids],
            [off[q]["reader_chars"] for q in ids],
        )
        tokens_on = [on[q]["reader_tokens"][0] for q in ids]
        tokens_off = [off[q]["reader_tokens"][0] for q in ids]
        ratio = sum(tokens_off) / sum(tokens_on)
        body.append(
            [name, f"{len(ids):,}", mean_text(chars_on), mean_text(tokens_on), mean_text(chars_off),
             mean_text(tokens_off), f"{ratio:.1f}"]
        )  # fmt: skip
    return tables.table(header, body)


def checks_table(spec: Mapping[str, Any], ctx: Any) -> str:
    on, off = ctx.rows(spec["on"]), ctx.rows(spec["off"])
    ids = [q for q in on if q in off]
    checks: list[tuple[str, Callable[[str], bool]]] = [
        (
            "The gate-off delivered count equals the gate-on pool",
            lambda q: off[q]["delivered"] == on[q]["pool"],
        ),
        (
            "Every gate-on delivered row id is among the gate-off delivered row ids",
            lambda q: set(on[q]["delivered_ids"]) <= set(off[q]["delivered_ids"]),
        ),
        (
            "The gate-off row records no pool and no kept count",
            lambda q: off[q]["pool"] is None and off[q]["kept"] is None,
        ),
        (
            "The gate-on delivered count is at most the kept count",
            lambda q: on[q]["delivered"] <= on[q]["kept"],
        ),
        (
            "Both runs hold the same gold session count",
            lambda q: on[q]["gold_total"] == off[q]["gold_total"],
        ),
    ]
    body = [[text, f"{sum(map(test, ids)):,}", f"{len(ids):,}"] for text, test in checks]
    return tables.table(
        ["Check on the committed rows", "Questions where it holds", "Questions"], body
    )


def small_table(spec: Mapping[str, Any], ctx: Any) -> str:
    rows = ctx.rows(spec["on"])
    header = [
        "Category",
        "Questions",
        "Kept 0 rows",
        "Kept fewer than 5 rows",
        "Kept above delivered",
    ]
    body = []
    for name, ids in groups(rows, ctx.profile.categories):
        total = len(ids)
        body.append(
            [
                name, f"{total:,}", share(sum(rows[q]["kept"] == 0 for q in ids), total),
                share(sum(rows[q]["kept"] < 5 for q in ids), total),
                f"{sum(rows[q]['kept'] > rows[q]['delivered'] for q in ids):,}",
            ]
        )  # fmt: skip
    return tables.table(header, body)


def lost_gold(on: Rows, off: Rows, question: str) -> int:
    """The gold sessions that the gate-off run delivered and the gate-on run did not."""
    return int(off[question]["gold_kept"]) - int(on[question]["gold_kept"])


def gold_table(spec: Mapping[str, Any], ctx: Any) -> str:
    on, off = ctx.rows(spec["on"]), ctx.rows(spec["off"])
    header = [
        "Category", "Questions", "Gold sessions", "Gold sessions in the pool (gate-off delivered rows)",
        "Gold sessions in the gate-on delivered rows", "Questions that lost a gold session",
        "Gold sessions lost", "Questions with more gold under the gate",
    ]  # fmt: skip
    answerable = {q: r for q, r in on.items() if r["gold_total"]}
    body = []
    for name, ids in groups(answerable, ctx.profile.categories):
        body.append(
            [
                name, f"{len(ids):,}", f"{sum(on[q]['gold_total'] for q in ids):,}",
                f"{sum(off[q]['gold_kept'] for q in ids):,}", f"{sum(on[q]['gold_kept'] for q in ids):,}",
                f"{sum(lost_gold(on, off, q) > 0 for q in ids):,}",
                f"{sum(max(lost_gold(on, off, q), 0) for q in ids):,}",
                f"{sum(lost_gold(on, off, q) < 0 for q in ids):,}",
            ]
        )  # fmt: skip
    return tables.table(header, body)


def outcome(on: Rows, off: Rows, question: str) -> str:
    right_on, right_off = bool(on[question]["correct"]), bool(off[question]["correct"])
    if right_off and not right_on:
        return "gained"
    if right_on and not right_off:
        return "lost"
    return "both right" if right_on else "both wrong"


def paired_table(spec: Mapping[str, Any], ctx: Any) -> str:
    on, off = ctx.rows(spec["on"]), ctx.rows(spec["off"])
    header = [
        "Category", "Questions", "Gained (gate off right, gate on wrong)",
        "Lost (gate on right, gate off wrong)", "Both right", "Both wrong", "Gained minus lost",
    ]  # fmt: skip
    body = []
    for name, ids in groups(on, ctx.profile.categories):
        count = {kind: sum(outcome(on, off, q) == kind for q in ids) for kind in OUTCOMES}
        body.append(
            [name, f"{len(ids):,}", count["gained"], count["lost"], count["both right"], count["both wrong"],
             f"{count['gained'] - count['lost']:+d}"]
        )  # fmt: skip
    return tables.table(header, body)


def profile_table(spec: Mapping[str, Any], ctx: Any) -> str:
    """What the gate-on row looked like for the questions of one outcome, by category."""
    if spec["outcome"] not in OUTCOMES:
        raise ValueError(
            f"table {spec.get('id', '?')}: the outcome {spec['outcome']!r} must be one of "
            f"{', '.join(OUTCOMES)}"
        )
    on, off = ctx.rows(spec["on"]), ctx.rows(spec["off"])
    header = [
        "Category", f"Questions ({spec['outcome']})", "Kept 0 rows", "Kept fewer than 5 rows",
        "A gold session absent from the delivered rows", "A gold session lost between the arms",
        "None of the four",
    ]  # fmt: skip
    chosen = {q: r for q, r in on.items() if outcome(on, off, q) == spec["outcome"]}
    body = []
    for name, ids in groups(chosen, ctx.profile.categories):
        absent = [on[q]["gold_kept"] < on[q]["gold_total"] for q in ids]
        flags = [
            (on[q]["kept"] == 0, on[q]["kept"] < 5, absent[i], lost_gold(on, off, q) > 0)
            for i, q in enumerate(ids)
        ]
        body.append(
            [name, f"{len(ids):,}", *(f"{sum(f[k] for f in flags):,}" for k in range(4)),
             f"{sum(not any(f) for f in flags):,}"]
        )  # fmt: skip
    return tables.table(header, body)


def bucket_table(spec: Mapping[str, Any], ctx: Any) -> str:
    on, off = ctx.rows(spec["on"]), ctx.rows(spec["off"])
    header = [
        "Kept rows of the gate-on run", "Questions", "Gate on correct", "Gate off correct, same questions",
        "Gained", "Lost",
    ]  # fmt: skip
    body = []
    for name, low, high in KEPT_BUCKETS:
        ids = [q for q, r in on.items() if low <= r["kept"] <= high]
        right_on, right_off = (sum(bool(rows[q]["correct"]) for q in ids) for rows in (on, off))
        kinds = [outcome(on, off, q) for q in ids]
        body.append(
            [name, f"{len(ids):,}", f"{right_on / len(ids) * 100:.2f}% ({right_on:,})",
             f"{right_off / len(ids) * 100:.2f}% ({right_off:,})", kinds.count("gained"), kinds.count("lost")]
        )  # fmt: skip
    return tables.table(header, body)


def case_count(directory: Path, rows: Rows) -> int:
    """The cases that a run ingested: the scored rows and the abstention rows of a retrieval run."""
    extra = directory / "abstention.jsonl"
    return len(rows) + (
        len(stats.jsonl_lines(extra.read_text(encoding="utf-8"))) if extra.is_file() else 0
    )


def ingest_table(spec: Mapping[str, Any], ctx: Any) -> str:
    header = ["Run", "Cases", "Ingest wall time, s", "Ingest wall time for one case, mean, s"]
    body = []
    for row in spec["row"]:
        directory = ctx.results / row["run"]
        metrics = json.loads((directory / tables.METRICS_NAME).read_text(encoding="utf-8"))
        seconds = metrics["store"]["ingestWallSeconds"]["value"]
        cases = case_count(directory, ctx.rows(row["run"]))
        body.append([row["cell"], f"{cases:,}", f"{seconds:,.1f}", f"{seconds / cases:.1f}"])
    return tables.table(header, body)


RENDERERS: dict[str, Callable[[Mapping[str, Any], Any], str]] = {
    "gate-size": size_table,
    "gate-reader": reader_table,
    "gate-checks": checks_table,
    "gate-small": small_table,
    "gate-gold": gold_table,
    "gate-paired": paired_table,
    "gate-profile": profile_table,
    "gate-bucket": bucket_table,
    "gate-ingest": ingest_table,
}
