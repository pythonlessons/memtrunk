#!/usr/bin/env python3
"""Compare two committed results of one benchmark as a paired difference.

Usage: compare_runs.py RESULT_A RESULT_B [--benchmark NAME] [--ids-file FILE] [--json]

RESULT_A and RESULT_B are result directories that hold ``questions.jsonl``. The script reads the
questions that both runs hold. For every scope it prints the accuracy of each run, the difference
in points with a 95 percent bootstrap interval (seed 7, 2,000 resamples), the questions that only
B answered correctly (gained) and only A answered correctly (lost), and the exact two-sided sign
test. The scopes are all, each split of the benchmark and each category. With ``--ids-file`` (one question id for
each line) the script adds the same scopes without those ids, and the listed ids alone.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import bench_stats
from bench_profile import PROFILES


def format_p(value: float) -> str:
    return "< 0.0001" if value < 0.0001 else f"{value:.4f}"


def format_table(scopes: dict[str, bench_stats.Pair]) -> str:
    header = f"{'scope':26} {'n':>5} {'A %':>6} {'B %':>6} {'difference':>22} {'gained':>6} {'lost':>5} {'p':>8}"
    lines = [header]
    for name, row in scopes.items():
        interval = f"{row.difference:+.2f} [{row.low:+.2f}, {row.high:+.2f}]"
        lines.append(
            f"{name:26} {row.questions:5d} {row.accuracy_a:6.2f} {row.accuracy_b:6.2f} "
            f"{interval:>22} {row.gained:6d} {row.lost:5d} {format_p(row.p_value):>8}"
        )
    return "\n".join(lines)


def read_ids(path: Path) -> frozenset[str]:
    return frozenset(
        line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    )


def main(argv: Sequence[str] | None = None, default_benchmark: str = "locomo") -> int:
    parser = argparse.ArgumentParser(description="Paired difference of two committed results.")
    parser.add_argument("--benchmark", choices=sorted(PROFILES), default=default_benchmark)
    parser.add_argument("result_a", type=Path)
    parser.add_argument("result_b", type=Path)
    parser.add_argument("--ids-file", type=Path, help="question ids, one for each line")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args(argv)
    try:
        a, b = (bench_stats.load_questions(path) for path in (args.result_a, args.result_b))
        listed = read_ids(args.ids_file) if args.ids_file else None
    except FileNotFoundError as exc:
        missing = Path(str(exc.filename)).parent.name if exc.filename else "a result"
        print(f"error: the result {missing} is missing", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not (scopes := bench_stats.paired_scopes(a, b, listed, PROFILES[args.benchmark])):
        print("error: the two results share no question", file=sys.stderr)
        return 1
    if args.json:
        print(
            json.dumps(
                {name: dataclasses.asdict(row) for name, row in scopes.items()},
                indent=2,
            )
        )
    else:
        print(format_table(scopes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
