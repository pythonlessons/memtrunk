#!/usr/bin/env python3
"""Compare two committed results as a paired difference. This is the LongMemEval entry of the shared script ``benchmarks/_shared/compare_runs.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_shared"))

import compare_runs  # noqa: E402

if __name__ == "__main__":
    sys.exit(compare_runs.main(default_benchmark="longmemeval"))
