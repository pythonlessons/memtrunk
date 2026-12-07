#!/usr/bin/env bash
# Download longmemeval_s_cleaned.json from the Hugging Face dataset xiaowu0162/longmemeval-cleaned
# and check its size and its SHA-256.
# Usage: fetch_dataset.sh [--dir DIR]
# DIR defaults to benchmarks/longmemeval/data, which git ignores. The file has 277,383,467 bytes.
# The script writes the file only when the size and the hash equal the pins. It never writes a file
# that differs. MEMTRUNK_LONGMEMEVAL_URL replaces the download address. Only the tests set it.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
export FETCH_FILE="longmemeval_s_cleaned.json"
export FETCH_PIN="${here}/longmemeval_s.sha256"
export FETCH_URL="${MEMTRUNK_LONGMEMEVAL_URL:-https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json}"
export FETCH_BYTES="${MEMTRUNK_LONGMEMEVAL_BYTES:-277383467}"
export FETCH_DEFAULT_DIR="${here}/../data"
export FETCH_PROG="$0"
FETCH_NOTICE="LongMemEval is licensed MIT: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
The history sessions hold filler from ShareGPT and UltraChat, which have their own terms. Check them before you share the file.
Source: https://github.com/xiaowu0162/LongMemEval (cleaned data on Hugging Face)"
export FETCH_NOTICE
exec bash "${here}/../../_shared/fetch_dataset.sh" "$@"
