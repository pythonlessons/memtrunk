#!/usr/bin/env bash
# Run the LoCoMo benchmark with one command.
#
#   benchmarks/locomo/run.sh --config benchmarks/locomo/config/llms.toml [--preset d2v3-llm]
#   benchmarks/locomo/run.sh --smoke --yes
#
# The steps are in benchmarks/_shared/run_benchmark.sh.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
export BENCH_NAME=locomo
export BENCH_HOME="${here}"
export BENCH_DATASET_FILE=locomo10.json
export BENCH_DEFAULT_PRESET=d2v3-llm
exec bash "${here}/../_shared/run_benchmark.sh" "$@"
