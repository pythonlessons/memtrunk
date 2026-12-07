#!/usr/bin/env python3
"""Write the generated tables of the results. This is the LongMemEval entry of the shared script ``benchmarks/_shared/render_results.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_shared"))

import render_results  # noqa: E402

if __name__ == "__main__":
    sys.exit(render_results.main(default_benchmark="longmemeval"))
