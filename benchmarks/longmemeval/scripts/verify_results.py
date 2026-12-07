#!/usr/bin/env python3
"""Recompute the numbers of the committed results. This is the LongMemEval entry of the shared script ``benchmarks/_shared/verify_results.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_shared"))

import verify_results  # noqa: E402

if __name__ == "__main__":
    sys.exit(verify_results.main(default_benchmark="longmemeval"))
