#!/usr/bin/env python3
"""Turn a local run directory into the committed evidence form. This is the LongMemEval entry of the shared script ``benchmarks/_shared/export_run.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_shared"))

import export_run  # noqa: E402

if __name__ == "__main__":
    sys.exit(export_run.main(default_benchmark="longmemeval"))
