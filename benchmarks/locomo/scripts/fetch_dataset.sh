#!/usr/bin/env bash
# Download locomo10.json from the LoCoMo repository of Snap Research and check its SHA-256.
# Usage: fetch_dataset.sh [--dir DIR]
# DIR defaults to benchmarks/locomo/data, which git ignores. The script writes the file only when
# the hash equals the pinned hash in locomo10.sha256. It never writes a file that differs.
# MEMTRUNK_LOCOMO_URL replaces the download address. Only the tests set it.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
export FETCH_FILE="locomo10.json"
export FETCH_PIN="${here}/locomo10.sha256"
export FETCH_URL="${MEMTRUNK_LOCOMO_URL:-https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json}"
export FETCH_DEFAULT_DIR="${here}/../data"
export FETCH_PROG="$0"
FETCH_NOTICE="LoCoMo is licensed CC BY-NC 4.0 (non-commercial use only): https://creativecommons.org/licenses/by-nc/4.0/
Source: https://github.com/snap-research/locomo (data/locomo10.json)"
export FETCH_NOTICE
exec bash "${here}/../../_shared/fetch_dataset.sh" "$@"
