#!/usr/bin/env python3
"""Print the environment of a run as JSON. This is the LongMemEval entry of the shared script ``benchmarks/_shared/collect_env.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_shared"))

import collect_env  # noqa: E402

if __name__ == "__main__":
    sys.exit(collect_env.main(default_benchmark="longmemeval"))
