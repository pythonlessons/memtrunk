#!/usr/bin/env bash
# Run the LongMemEval benchmark with one command.
#
#   benchmarks/longmemeval/run.sh [--preset retrieval-gate-on]
#   benchmarks/longmemeval/run.sh --config benchmarks/longmemeval/config/llms.toml --preset raw
#   benchmarks/longmemeval/run.sh --smoke --yes
#
# The steps are in benchmarks/_shared/run_benchmark.sh.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
export BENCH_NAME=longmemeval
export BENCH_HOME="${here}"
export BENCH_DATASET_FILE=longmemeval_s_cleaned.json
export BENCH_DEFAULT_PRESET=retrieval-gate-on
exec bash "${here}/../_shared/run_benchmark.sh" "$@"
