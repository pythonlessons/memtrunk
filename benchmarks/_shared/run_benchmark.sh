#!/usr/bin/env bash
# Run a benchmark with one command. Each benchmark folder has a run.sh that sets these variables
# and calls this script: BENCH_NAME, BENCH_HOME (the folder), BENCH_DATASET_FILE and
# BENCH_DEFAULT_PRESET.
#
# The steps: check Python and the install, fetch and check the dataset, check the config, print the
# estimate and ask, check the endpoint (preflight), run the stages in a new session through
# memtrunk_benchmarks/run_qa.sh, then export, verify and index the result.
# Run the same command again to resume. Press Ctrl-C to stop watching: the run goes on.
# A preset with the runner "retrieval" needs no config and makes no paid call.
set -euo pipefail

here="${BENCH_HOME}"
repo="$(cd "${here}/../.." && pwd)"
data_dir="${here}/data"

usage() {
  cat <<EOF
usage: run.sh --config FILE [options]
       run.sh --smoke --yes
       run.sh --status [RUN_ID]
       run.sh --stop [RUN_ID]

  --config FILE          the LLM config, copied from config/llms.example.toml
  --preset NAME          a file name in config/presets (default ${BENCH_DEFAULT_PRESET})
  --smoke                the offline stub path: no key, no network, a few seconds
  --yes                  start without asking (needed when the input is not a terminal)
  --max-total-tokens N   stop the run after N reader and judge tokens
  --runs-dir DIR         local run directories (default benchmarks/${BENCH_NAME}/runs)
  --results-dir DIR      the committed results (default benchmarks/${BENCH_NAME}/results)
  --data-dir DIR         where the dataset goes (default benchmarks/${BENCH_NAME}/data)
  --allow-dirty          run on a tree with changes: the run id ends with -dirty
  --allow-loose-key      warn, not refuse, when a key file is readable by other users
  --new                  measure again when this commit and preset already have a finished run
  --status [RUN_ID]      show the progress of a run (the newest run by default)
  --stop [RUN_ID]        stop the running chain: run the same command again to resume
  --shard I/N            run shard I of N of a QA preset: a share of the questions, not exported
                         (run_sharded.sh starts all N)
  --merge-shards N       join the N finished shards of this commit and preset, then export the run
  --without-shards I..   with --merge-shards: leave out the named unfinished shards and make a
                         labelled partial run of the others
  --stop-shards          stop every running shard chain in the runs directory
  --watch-spend USD      with --shard-count N and --stop-file FILE: when the spend of the shards
                         passes USD, make the file and stop every shard (run_sharded.sh starts it)
EOF
}

smoke=0
fetch=1
needs_install=1
passthrough=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    -h | --help)
      usage
      exit 0
      ;;
    --data-dir)
      if [ "$#" -lt 2 ]; then
        echo "run.sh: --data-dir needs a directory" >&2
        exit 2
      fi
      data_dir="$2"
      shift 2
      ;;
    --smoke)
      smoke=1
      fetch=0
      passthrough+=("$1")
      shift
      ;;
    --status | --stop | --stop-shards | --watch-spend)
      fetch=0
      needs_install=0
      passthrough+=("$1")
      shift
      ;;
    *)
      passthrough+=("$1")
      shift
      ;;
  esac
done

if [ "${needs_install}" = 0 ]; then
  modules=""
elif [ "${smoke}" = 1 ]; then
  modules="memtrunk_benchmarks, memtrunk_memory"
else
  modules="memtrunk_benchmarks, memtrunk_memory, numpy, fastembed"
fi

python=""
first_new_enough=""
for candidate in "${MEMTRUNK_PYTHON:-}" python3 python3.14 python3.13 python3.12; do
  if [ -z "${candidate}" ] || ! command -v "${candidate}" >/dev/null 2>&1; then
    continue
  fi
  if ! "${candidate}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
    continue
  fi
  first_new_enough="${first_new_enough:-${candidate}}"
  if [ -z "${modules}" ] || "${candidate}" -c "import ${modules}" 2>/dev/null; then
    python="$(command -v "${candidate}")"
    break
  fi
done

if [ -z "${python}" ]; then
  if [ -z "${first_new_enough}" ]; then
    echo "run.sh: Python 3.12 or newer is not on the PATH. Install it, or set MEMTRUNK_PYTHON." >&2
    exit 1
  fi
  echo "run.sh: ${first_new_enough} cannot import: ${modules}." >&2
  echo "Install memtrunk with the local extra into a virtual environment, from the repository root:" >&2
  echo "  cd ${repo} && python3 -m venv .venv && . .venv/bin/activate \\" >&2
  echo "    && pip install -e 'memory[local]' && pip install -e . --no-deps" >&2
  echo "Then run this script again from that environment. 'memtrunk model fetch' loads the embedding model." >&2
  exit 1
fi

if [ "${fetch}" = 1 ]; then
  bash "${here}/scripts/fetch_dataset.sh" --dir "${data_dir}"
  data_dir="$(cd "${data_dir}" && pwd)"
  passthrough+=(--dataset "${data_dir}/${BENCH_DATASET_FILE}")
fi

exec "${python}" "${repo}/benchmarks/_shared/bench_run.py" --benchmark "${BENCH_NAME}" ${passthrough[@]+"${passthrough[@]}"}
