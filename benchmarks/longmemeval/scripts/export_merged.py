#!/usr/bin/env python3
"""Export a merged LongMemEval run that a newer tree joined. This is the LongMemEval entry of the shared script ``benchmarks/_shared/export_merged.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_shared"))

import export_merged  # noqa: E402

if __name__ == "__main__":
    sys.exit(export_merged.main(default_benchmark="longmemeval"))
