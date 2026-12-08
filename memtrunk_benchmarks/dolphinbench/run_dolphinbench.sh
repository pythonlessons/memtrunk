#!/usr/bin/env bash
# Run every stage of a DolphinBench run in a new session. Run the same command again to resume.
# Usage: run_dolphinbench.sh --output DIR --config FILE --clone DIR --grading judged|partial
#                            [--env-file FILE]
# DIR is the output directory of the run. The script writes its files at the top level of DIR:
# run.log, state.json, the lock .run.lock, one .stage-*.done marker for each finished stage, and
# DONE after the last stage. The script starts every stage in DIR, with the clone on PYTHONPATH.
# The stages are: a free check of the environment, ingest, evaluate and, in judged mode, package.
# A stage with a marker is skipped. A failed stage stops the chain and leaves the run resumable.
# The spend ceiling comes from MEMTRUNK_DOLPHINBENCH_BUDGET_USD, a number above 0. The interpreter
# comes from MEMTRUNK_DOLPHINBENCH_PYTHON, which `run` sets. The script refuses to start without
# it, because an interpreter found through PATH could change when an env file sets PATH.
# The script and its arguments never hold a secret.
# An --env-file with mode 0600 is sourced by each stage process only. The script never reads it.
# A start on a run directory that a live chain holds stops with a message and a non-zero status.
# This script is a weaker gate than `python -m memtrunk_benchmarks.dolphinbench run`: it has no
# --yes and it does not check the environment before it detaches. A second start must resume a run
# without a prompt, so the checks live in `run`. Start the script through `run`. The first stage
# of the chain still checks the environment, after the env file is sourced, and it runs before any
# paid call.
# MEMTRUNK_DOLPHINBENCH_FOREGROUND=1 runs the chain in the caller process and copies the log.
set -euo pipefail
set +x

script="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
script_dir="$(dirname "${script}")"
package_parent="$(cd "${script_dir}/../.." && pwd)"
# The lock functions of the QA runner work for any run directory: sourcing returns at once.
# shellcheck source=../run_qa.sh
source "${script_dir}/../run_qa.sh"
set +x

forward=("$@")
output="" config="" clone="" grading="" env_file=""

usage() {
  echo "usage: $0 --output DIR --config FILE --clone DIR --grading judged|partial [--env-file FILE]" >&2
}

now() {
  date -u +%Y-%m-%dT%H:%M:%SZ
}

while [ "$#" -gt 0 ]; do
  if [ "$#" -lt 2 ]; then
    usage
    exit 2
  fi
  case "$1" in
    --output) output=$2 ;;
    --config) config=$2 ;;
    --clone) clone=$2 ;;
    --grading) grading=$2 ;;
    --env-file) env_file=$2 ;;
    *)
      usage
      exit 2
      ;;
  esac
  shift 2
done
if [ -z "${output}" ] || [ -z "${config}" ] || [ -z "${clone}" ] || [ -z "${grading}" ]; then
  usage
  exit 2
fi
case "${grading}" in
  judged | partial) ;;
  *)
    echo "== --grading must be judged or partial" >&2
    exit 2
    ;;
esac
if [ ! -f "${config}" ] || [ ! -d "${clone}" ]; then
  echo "== the config file or the clone folder does not exist" >&2
  exit 2
fi
if [ -z "${MEMTRUNK_DOLPHINBENCH_PYTHON:-}" ]; then
  echo "== set MEMTRUNK_DOLPHINBENCH_PYTHON to the interpreter: the run command sets it" >&2
  exit 2
fi
budget="${MEMTRUNK_DOLPHINBENCH_BUDGET_USD:-}"
if ! [[ "${budget}" =~ ^(0|[1-9][0-9]*)(\.[0-9]+)?$ ]] || ! [[ "${budget}" =~ [1-9] ]]; then
  echo "== set MEMTRUNK_DOLPHINBENCH_BUDGET_USD to the spend ceiling in USD, a number above 0" >&2
  exit 2
fi
if [ -n "${env_file}" ]; then
  if [ ! -f "${env_file}" ]; then
    echo "== the env file does not exist" >&2
    exit 2
  fi
  if [ -z "$(find "${env_file}" -maxdepth 0 -perm 600)" ]; then
    echo "== the env file must have mode 0600: run chmod 600 on it" >&2
    exit 2
  fi
fi

mkdir -p "${output}"
log="${output}/run.log"
lock="${output}/.run.lock"
python="${MEMTRUNK_DOLPHINBENCH_PYTHON}"

if [ -z "${MEMTRUNK_DOLPHINBENCH_DETACHED:-}" ] && [ -z "${MEMTRUNK_DOLPHINBENCH_FOREGROUND:-}" ]; then
  holder=$(live_holder)
  if [ -n "${holder}" ]; then
    held_message "${holder}" "${lock}" >&2
    exit 1
  fi
  claim=$(dead_claim)
  if [ -n "${claim}" ]; then
    died_message "${claim}" >&2
    exit 1
  fi
  export MEMTRUNK_DOLPHINBENCH_DETACHED=1
  if command -v setsid >/dev/null 2>&1; then
    setsid nohup bash "${script}" "${forward[@]}" >>"${log}" 2>&1 </dev/null &
  else
    python3 -c 'import os,sys; os.fork() and sys.exit(0); os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
      bash "${script}" "${forward[@]}" >>"${log}" 2>&1 </dev/null
  fi
  echo "started in a new session, log: ${log}"
  exit 0
fi

if [ -n "${MEMTRUNK_DOLPHINBENCH_FOREGROUND:-}" ]; then
  exec > >(tee -a "${log}") 2>&1
fi
if ! take_lock; then
  exit 1
fi
trap release_lock EXIT

started="$(now)"
stage="start"
child=""

write_state() {
  printf '{"schema":1,"status":"%s","stage":"%s","grading":"%s","budget_usd":%s,"started_utc":"%s","updated_utc":"%s","pid":%s}\n' \
    "$1" "$2" "${grading}" "${budget}" "${started}" "$(now)" "$$" >"${output}/state.json.tmp"
  mv "${output}/state.json.tmp" "${output}/state.json"
}

on_signal() {
  trap '' TERM INT
  if [ -n "${child}" ]; then
    kill -TERM "${child}" 2>/dev/null || true
    wait "${child}" 2>/dev/null || true
  fi
  write_state stopped "${stage}"
  echo "== $(now) stopped by a signal during stage ${stage}: run the same command again to resume"
  exit 143
}
trap on_signal TERM INT

# The subshell is the only process that reads the env file, and it replaces itself with the stage.
# The file cannot print into the log: its stdout and stderr go to /dev/null, so a syntax error or
# an echo never copies a line of it. The sentinel proves that the subshell passed the file and
# reached the stage: an "exit 0" in the file ends the subshell without the sentinel, and the
# stage then counts as failed. The variables that the subshell needs are read-only while the
# file is sourced, so an assignment to one of them makes the file refused. A file that turns on
# tracing is switched off again inside the same silent group, so no trace line reaches the log.
run_stage() {
  local name=$1
  shift
  stage="${name}"
  write_state running "${name}"
  echo "== $(now) stage ${name}"
  local sentinel="${output}/.stage-start.$$"
  rm -f "${sentinel}"
  (
    cd "${output}"
    set +x
    if [ -n "${env_file}" ]; then
      readonly sentinel output clone budget package_parent env_file
      set -a
      set +e
      # shellcheck disable=SC1090
      { . "${env_file}"; sourced=$?; set +x; } >/dev/null 2>&1
      set -e
      set +a
      if [ "${sourced}" -ne 0 ]; then
        echo "== the env file cannot be read as shell assignments" >&2
        exit 1
      fi
    fi
    export MEMTRUNK_DOLPHINBENCH_BUDGET_USD="${budget}"
    export PYTHONPATH="${clone}:${package_parent}" PYTHONDONTWRITEBYTECODE=1
    builtin : >"${sentinel}"
    builtin exec "$@"
  ) &
  child=$!
  local status=0
  wait "${child}" || status=$?
  child=""
  if [ "${status}" -eq 0 ] && [ ! -e "${sentinel}" ]; then
    echo "== stage ${name} did not start: the env file ended its process early"
    status=1
  fi
  rm -f "${sentinel}"
  return "${status}"
}

fail() {
  write_state failed "$1"
  echo "== stage $1 failed: run the same command again to resume"
  exit 1
}

finished() {
  [ -e "${output}/.stage-$1.done" ]
}

stage_once() {
  local name=$1 marker=$2
  shift 2
  if finished "${marker}"; then
    echo "== stage ${name} skipped: it finished before"
    return 0
  fi
  run_stage "${name}" "$@" || fail "${name}"
  touch "${output}/.stage-${marker}.done"
}

rm -f "${output}/DONE"
run_stage preflight "${python}" -m memtrunk_benchmarks.dolphinbench check-env \
  --grading "${grading}" --record "${output}/env.json" || fail preflight
stage_once ingest ingest "${python}" -m harness.runner ingest --config "${config}" --confirm-paid-calls
if [ "${grading}" = judged ]; then
  stage_once evaluate evaluate-judged "${python}" -m harness.runner evaluate --config "${config}" --confirm-paid-calls
  stage_once package package "${python}" -m harness.runner package --config "${config}"
else
  stage_once evaluate evaluate-partial "${python}" -m memtrunk_benchmarks.dolphinbench.partial_run "${config}"
fi
write_state done done
echo "== done"
touch "${output}/DONE"
