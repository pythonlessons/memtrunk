#!/usr/bin/env python3
"""Add a fact that the runner did not record to the directory of a finished run.

Usage: add_run_addendum.py --run-dir DIR [--recallDeadlineMs N --recallDeadlineDefaultMs N]
                           [--reason REASON]

The script writes ``addendum.json`` in the run directory. The export copies it into the result.
Only the keys of ``run_addendum.KEYS`` are allowed. The script edits no other file. A recorded
setting of the manifest stays as it is, and a value that contradicts it is refused.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import run_addendum


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the addendum of a run directory.")
    parser.add_argument("--run-dir", type=Path, required=True)
    for key in run_addendum.INTEGER_KEYS:
        parser.add_argument(f"--{key}", type=int, help="milliseconds")
    parser.add_argument(
        f"--{run_addendum.TEXT_KEY}",
        choices=run_addendum.REASONS,
        help="one of the allowed reasons",
    )
    args = parser.parse_args(argv)
    updates = {key: value for key in run_addendum.KEYS if (value := getattr(args, key)) is not None}
    if not updates:
        parser.error("give at least one key to add")
    if not (args.run_dir / "manifest.json").is_file():
        print(f"add_run_addendum: {args.run_dir.name} is not a run directory", file=sys.stderr)
        return 1
    try:
        existing = run_addendum.load(args.run_dir) or {}
        for key, value in updates.items():
            if key in existing and existing[key] != value:
                print(
                    f"add_run_addendum: warning: {key} was {existing[key]!r} and is now {value!r}",
                    file=sys.stderr,
                )
        merged = run_addendum.write(args.run_dir, updates)
    except ValueError as exc:
        print(f"add_run_addendum: {exc}", file=sys.stderr)
        return 1
    print(f"add_run_addendum: wrote {run_addendum.NAME} ({', '.join(sorted(merged))})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
