"""The statistics and the result files that the scripts of every benchmark folder share.

Standard library only. The scripts `compare_runs.py` and `verify_results.py` import this module,
so a number in a table and a number in a comparison come from the same code. A profile from
`bench_profile.py` names the buckets and the splits of one benchmark.
"""

from __future__ import annotations

import json
import random
import re
from array import array
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from math import comb
from pathlib import Path
from typing import Any

import stats_util
from bench_profile import LOCOMO, Profile

BOOTSTRAP_SEED = 7
BOOTSTRAP_RESAMPLES = 2000
WILSON_Z = 1.96
QUESTIONS_NAME = "questions.jsonl"
ABSTENTION_NAME = "abstention.jsonl"
ANSWERABLE = "answerable"
RESULT_MAX_BYTES = 2 * 1024 * 1024


def wilson(correct: int, total: int, z: float = WILSON_Z) -> tuple[float, float]:
    """The Wilson score interval of a share, in percent."""
    low, high = stats_util.wilson(correct, total, z)
    return low * 100, high * 100


def sign_test(gained: int, lost: int) -> float:
    """The exact two-sided sign test (the exact McNemar test) on the questions that differ."""
    total = gained + lost
    if total == 0:
        return 1.0
    tail = sum(comb(total, i) for i in range(min(gained, lost) + 1)) / 2**total
    return min(1.0, 2 * tail)


@cache
def _draws(size: int, seed: int, resamples: int) -> array[int]:
    """The question indices of every resample, one after the other, for one sample size.

    The draws depend on the size, the seed and the resample count only, so every comparison of the
    same size reuses them."""
    rng = random.Random(seed)
    return array("I", (rng.randrange(size) for _ in range(size * resamples)))


def bootstrap_interval(
    differences: Sequence[int],
    *,
    seed: int = BOOTSTRAP_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float]:
    """The 95 percent bootstrap interval of the mean of paired differences, in points."""
    size = len(differences)
    draws, pick = _draws(size, seed, resamples), differences.__getitem__
    means = sorted(
        sum(map(pick, draws[start : start + size])) / size * 100
        for start in range(0, size * resamples, size)
    )
    return means[round(resamples * 0.025)], means[round(resamples * 0.975) - 1]


@dataclass(frozen=True, slots=True)
class Pair:
    """A paired comparison of two runs over the questions that both answered."""

    questions: int
    accuracy_a: float
    accuracy_b: float
    difference: float
    low: float
    high: float
    gained: int
    lost: int
    p_value: float


def pair(outcomes: Sequence[tuple[bool, bool]]) -> Pair | None:
    """Compare ``(correct in A, correct in B)`` pairs. None when there is no pair."""
    if not outcomes:
        return None
    differences = [int(b) - int(a) for a, b in outcomes]
    gained, lost = sum(d > 0 for d in differences), sum(d < 0 for d in differences)
    size = len(outcomes)
    accuracy_a = sum(a for a, _ in outcomes) / size * 100
    accuracy_b = sum(b for _, b in outcomes) / size * 100
    low, high = bootstrap_interval(differences)
    return Pair(
        size, accuracy_a, accuracy_b, accuracy_b - accuracy_a, low, high, gained, lost,
        sign_test(gained, lost),
    )  # fmt: skip


def load_questions(run_dir: Path) -> dict[str, dict[str, Any]]:
    """The rows of ``questions.jsonl`` of a result directory, keyed by question id."""
    path = run_dir / QUESTIONS_NAME
    rows = (json.loads(line) for line in jsonl_lines(path.read_text(encoding="utf-8")))
    return {row["id"]: row for row in rows}


def accuracy_rows(
    rows: Iterable[Mapping[str, Any]], profile: Profile = LOCOMO
) -> dict[str, tuple[int, int]]:
    """``(questions, correct)`` for ``overall`` and for each category that appears."""
    counts: dict[str, list[int]] = {"overall": [0, 0]}
    bucket = profile.abstention_bucket
    for row in rows:
        scopes = ["overall", row["category"]]
        if bucket and row["category"] != bucket:
            scopes.append(ANSWERABLE)
        for scope in scopes:
            entry = counts.setdefault(scope, [0, 0])
            entry[0] += 1
            entry[1] += bool(row["correct"])
    if bucket and bucket not in counts:
        counts.pop(ANSWERABLE, None)
    ordered = [
        "overall",
        *([ANSWERABLE] if ANSWERABLE in counts else []),
        *(c for c in profile.categories if c in counts),
        *sorted(counts.keys() - {"overall", ANSWERABLE, *profile.categories}),
    ]
    return {scope: (counts[scope][0], counts[scope][1]) for scope in ordered}


def task_averaged(rows: Iterable[Mapping[str, Any]]) -> float | None:
    """The mean of the accuracy of each question type, in percent.

    A row names its type in ``question_type``. An abstention question counts inside its own type.
    None when no row names a type."""
    groups: dict[str, list[bool]] = {}
    for row in rows:
        if (name := row.get("question_type")) is not None:
            groups.setdefault(name, []).append(bool(row["correct"]))
    if not groups:
        return None
    return sum(sum(flags) / len(flags) for flags in groups.values()) / len(groups) * 100


def jsonl_lines(text: str) -> list[str]:
    """The lines of a JSON Lines text. Only a newline ends a line.

    ``str.splitlines`` also splits at U+2028, U+2029 and U+0085, which JSON allows inside a string
    and ``json.dumps`` writes as they are. A split there cuts a row in the middle."""
    return [line for line in text.split("\n") if line]


FIRST_QUESTIONS = 50
MIN_FIRST_QUESTIONS = 10


def empty_recall_reason(rows: Iterable[Mapping[str, Any]]) -> str | None:
    """A reason when every recall of a run is empty, or when most of the first 50 are.

    A row names the memories of its recall in ``delivered``, or in ``pool``. A row with neither is
    not counted, so a result that does not record them is not judged. The second rule needs at
    least 10 of the first recalls, so a tiny run is judged only when every recall is empty. The
    runner applies the same rule before the read stage: ``memtrunk_benchmarks/_qa_guard.py``."""
    counts = [
        value
        for row in rows
        if isinstance(
            value := row["delivered"] if isinstance(row.get("delivered"), int) else row.get("pool"),
            int,
        )
    ]
    if not counts:
        return None
    first = counts[:FIRST_QUESTIONS]
    if all(n == 0 for n in counts):
        return f"all {len(counts)} recalls returned no memory"
    if len(first) >= MIN_FIRST_QUESTIONS and sum(n == 0 for n in first) * 2 > len(first):
        return f"{sum(n == 0 for n in first)} of the first {len(first)} recalls returned no memory"
    return None


def load_abstention(directory: Path) -> list[dict[str, Any]]:
    """The abstention rows of a retrieval result, or an empty list for another result."""
    path = directory / ABSTENTION_NAME
    if not path.is_file():
        return []
    return [json.loads(line) for line in jsonl_lines(path.read_text(encoding="utf-8"))]


def retrieval_counts(
    rows: Sequence[Mapping[str, Any]], held: Sequence[Mapping[str, Any]]
) -> dict[str, tuple[int, int]]:
    """``(questions, hits)`` of the share measures of a retrieval run besides recall_any@5."""
    counts = {"recall_all@5": (len(rows), sum(bool(r["all5"]) for r in rows))}
    if held:
        counts["abstention proxy"] = (len(held), sum(bool(r["unsupported"]) for r in held))
    return counts


def retrieval_means(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """The mean measures of a retrieval run, as fractions. Empty without a row."""
    if not rows:
        return {}
    return {
        "ndcg@10": sum(r["ndcg10"] for r in rows) / len(rows),
        "mrr": sum(r["rr"] for r in rows) / len(rows),
    }


def paired_scopes(
    a: Mapping[str, Mapping[str, Any]],
    b: Mapping[str, Mapping[str, Any]],
    listed: frozenset[str] | None = None,
    profile: Profile = LOCOMO,
) -> dict[str, Pair]:
    """The pairs of every scope: all, each split, each category, and the ids-file variants."""
    shared = [question for question in a if question in b]
    selectors: dict[str, Any] = {"all": lambda q: True}
    for split in profile.splits:
        selectors[split] = lambda q, s=split: profile.split_of(q) == s
    if listed is not None:
        selectors["all without listed"] = lambda q: q not in listed
        for split in profile.splits:
            selectors[f"{split} without listed"] = lambda q, s=split: (
                profile.split_of(q) == s and q not in listed
            )
        selectors["listed only"] = lambda q: q in listed
    if profile.abstention_bucket:
        selectors[ANSWERABLE] = lambda q: b[q]["category"] != profile.abstention_bucket
    selectors |= {
        category: (lambda q, c=category: b[q]["category"] == c) for category in profile.categories
    }
    scopes = {}
    for name, keep in selectors.items():
        outcomes = [(bool(a[q]["correct"]), bool(b[q]["correct"])) for q in shared if keep(q)]
        if result := pair(outcomes):
            scopes[name] = result
    return scopes


ROW_STRINGS = ("id", "category", "split", "question_type")
ROW_BOOLEANS = ("correct", "all5", "unsupported")
ROW_NUMBERS = (
    "rr", "ndcg10", "recalled_tokens", "haystack_tokens", "delivered", "pool", "kept",
    "formatted_chars", "reader_chars", "scorer_ms", "gold_total", "gold_kept",
)  # fmt: skip
ROW_LISTS = ("delivered_ids", "ranked", "reader_tokens", "judge_tokens")
ROW_FIELDS = frozenset((*ROW_STRINGS, *ROW_BOOLEANS, *ROW_NUMBERS, *ROW_LISTS))
ROW_TEXT = re.compile(r"[A-Za-z0-9_.# -]{1,64}")
ROW_ITEM = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_item(value: Any) -> bool:
    """An item of a list field: a number, nothing, or an id with no space."""
    return (
        value is None
        or is_number(value)
        or (isinstance(value, str) and ROW_ITEM.fullmatch(value) is not None)
    )


def row_problems(row: Mapping[str, Any], profile: Profile = LOCOMO) -> list[str]:
    """Problems of one row of ``questions.jsonl``: an unknown key, a wrong type or free text.

    A row holds ids, flags and numbers. A string field holds a short name of the characters
    ``A-Z a-z 0-9 _ . # -`` and a space. The fields ``category``, ``split`` and ``question_type``
    hold one of the names that the profile of the benchmark lists. A list holds numbers or ids with
    no space. No field holds the text of a question, an answer or a memory."""
    problems = [f"the key {key!r} is not allowed" for key in sorted(set(row) - ROW_FIELDS)]
    closed = {
        "category": profile.row_categories,
        "split": profile.row_splits,
        "question_type": frozenset(profile.question_types),
    }
    for key in ROW_STRINGS:
        if key in row and not (isinstance(row[key], str) and ROW_TEXT.fullmatch(row[key])):
            problems.append(f"{key} must be a short name, not free text")
        elif key in closed and key in row and row[key] not in closed[key]:
            problems.append(f"{key} must be one of the names of {profile.title}")
    for key in ROW_BOOLEANS:
        if key in row and not isinstance(row[key], bool):
            problems.append(f"{key} must be true or false")
    for key in ROW_NUMBERS:
        if key in row and row[key] is not None and not is_number(row[key]):
            problems.append(f"{key} must be a number")
    for key in ROW_LISTS:
        if (
            key in row
            and row[key] is not None
            and not (isinstance(row[key], list) and all(is_item(v) for v in row[key]))
        ):
            problems.append(f"{key} must be a list of numbers or ids")
    return problems
