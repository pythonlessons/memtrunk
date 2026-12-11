#!/usr/bin/env bash
# Run every stage of the QA benchmark in a new session. Run the same command again to resume.
# Usage: run_qa.sh RUN_DIR OPTIONS...
# OPTIONS go to "python -m memtrunk_benchmarks.qa_bench" for each stage. Give --benchmark, --dataset
# and --yes. Options such as --consolidate, --consolidation-lookahead, --sample-per-type,
# --max-total-tokens, --require-preflight, --selection, --max-chars and --k pass through.
# --preflight and --estimate make no stage. --from-run and --grid make their own run directories.
# The script refuses all four.
# The script sets --out, --stages and --resume. It writes RUN_DIR/DONE only after every stage ends.
# The report stage fails, and DONE stays absent, while a call that returned no answer text has an error record.
# The endpoint settings come from the MEMTRUNK_QA_* environment variables.
# MEMTRUNK_QA_MODULE names a retrieval bench that has --out and --resume. The script then runs that
# module once, with OPTIONS, as one stage called retrieve, and it adds no --stages option.
# A start on a run directory that a live chain holds stops with a message and a non-zero status.
# A first start runs "qa_bench --reuse-preflight" once in the foreground, before it starts the chain.
# The check changes nothing and makes no model call. A resume of a decided run passes it. When
# --reuse auto refuses the run, the script prints the reasons and the ways out, writes them to
# RUN_DIR/REUSE_REFUSED, and exits with status 20. It starts no chain. Run the command again
# with --reuse never, with --reuse partial, or with a request that matches a finished store.
# A later start that passes the check removes REUSE_REFUSED. Any other non-zero status of the check
# is the status of the script. A stage that exits with status 20 writes REUSE_REFUSED too.
set -euo pipefail

# One chain at a time for a run directory. The lock is a symbolic link whose target is the
# process id of the holder, so a link left by a killed chain is found and replaced.
# Creating a link with "ln -s" fails when the name exists, so only one starter can create it.
# To replace a link of a dead holder, a starter first claims that dead process id with a second
# link. Only one starter can hold the claim, so only one starter removes the dead link.
live_holder() {
  local holder
  holder=$(readlink "${lock}" 2>/dev/null || true)
  if [ -n "${holder}" ] && kill -0 "${holder}" 2>/dev/null; then
    echo "${holder}"
  fi
}

held_message() {
  echo "== another chain (process $1) holds this run directory: if that process is not a chain of this run, remove $2 and run the same command again"
}

died_message() {
  echo "== a chain that died left $1: remove it and run the same command again"
}

dead_claim() {
  local holder claim claimer
  holder=$(readlink "${lock}" 2>/dev/null || true)
  case "${holder}" in
    '' | *[!0-9]*) return 0 ;;
  esac
  claim="${lock}.evict.${holder}"
  claimer=$(readlink "${claim}" 2>/dev/null || true)
  if [ -n "${claimer}" ] && ! kill -0 "${claimer}" 2>/dev/null; then
    echo "${claim}"
  fi
}

owns_lock() {
  [ "$(readlink "${lock}" 2>/dev/null || true)" = "$$" ]
}

take_lock() {
  local attempt holder claim claimer
  for attempt in 1 2 3; do
    if ln -sn "$$" "${lock}" 2>/dev/null && owns_lock; then
      return 0
    fi
    holder=$(readlink "${lock}" 2>/dev/null || true)
    if [ -z "${holder}" ]; then
      continue
    fi
    case "${holder}" in
      *[!0-9]*)
        echo "== ${lock} does not name a process: remove it and run the same command again"
        return 1
        ;;
    esac
    if kill -0 "${holder}" 2>/dev/null; then
      held_message "${holder}" "${lock}"
      return 1
    fi
    claim="${lock}.evict.${holder}"
    if ! ln -sn "$$" "${claim}" 2>/dev/null; then
      claimer=$(readlink "${claim}" 2>/dev/null || true)
      if [ -n "${claimer}" ] && ! kill -0 "${claimer}" 2>/dev/null; then
        died_message "${claim}"
      else
        held_message "${claimer:-unknown}" "${claim}"
      fi
      return 1
    fi
    if [ "$(readlink "${lock}" 2>/dev/null || true)" = "${holder}" ]; then
      unlink "${lock}" 2>/dev/null || true
    fi
    unlink "${claim}" 2>/dev/null || true
  done
  echo "== could not take the lock on this run directory"
  return 1
}

release_lock() {
  if owns_lock; then
    unlink "${lock}" 2>/dev/null || true
  fi
}

refused_message() {
  echo "== refused by the reuse guard: run again with --reuse never, run again with --reuse partial, or change the request to match a finished store"
}

# Write the marker in one step, so that a reader never sees half of it.
write_refusal() {
  printf '%s\n' "$1" >"${refused_file}.$$.tmp"
  mv -f "${refused_file}.$$.tmp" "${refused_file}"
}

reuse_preflight() {
  local output rc=0
  output=$("${python}" -m memtrunk_benchmarks.qa_bench "$@" --stages ingest --out "${run_dir}" --resume --reuse-preflight 2>&1) || rc=$?
  if [ "${rc}" -eq 0 ]; then
    return 0
  fi
  printf '%s\n' "${output}" >&2
  if [ "${rc}" -eq 20 ]; then
    write_refusal "${output}
$(refused_message)"
    refused_message >&2
  fi
  exit "${rc}"
}

if [ "${BASH_SOURCE[0]}" != "$0" ]; then
  return 0
fi

if [ "$#" -lt 2 ]; then
  echo "usage: $0 RUN_DIR OPTIONS..." >&2
  exit 2
fi
script="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
run_dir=$1
shift
for option in "$@"; do
  case "${option}" in
    --preflight | --estimate | --from-run | --grid)
      echo "${option} runs no stage: run python -m memtrunk_benchmarks.qa_bench ${option} directly" >&2
      exit 2
      ;;
  esac
done
mkdir -p "${run_dir}"
log="${run_dir}/run_qa.log"
lock="${run_dir}/.run_qa.lock"
refused_file="${run_dir}/REUSE_REFUSED"
python="${MEMTRUNK_QA_PYTHON:-python3}"
export MEMTRUNK_QA_VIA_SHELL=1

if [ -z "${MEMTRUNK_QA_DETACHED:-}" ]; then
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
  if [ -z "${MEMTRUNK_QA_MODULE:-}" ]; then
    reuse_preflight "$@"
  fi
  rm -f "${refused_file}"
  export MEMTRUNK_QA_DETACHED=1
  if command -v setsid >/dev/null 2>&1; then
    setsid nohup bash "${script}" "${run_dir}" "$@" >>"${log}" 2>&1 </dev/null &
  else
    python3 -c 'import os,sys; os.fork() and sys.exit(0); os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
      bash "${script}" "${run_dir}" "$@" >>"${log}" 2>&1 </dev/null
  fi
  echo "started in a new session, log: ${log}"
  exit 0
fi

if ! take_lock; then
  exit 1
fi
trap release_lock EXIT

if [ -n "${MEMTRUNK_QA_MODULE:-}" ]; then
  echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) stage retrieve"
  if ! "${python}" -m "${MEMTRUNK_QA_MODULE}" "$@" --out "${run_dir}" --resume; then
    echo "== stage retrieve failed: run the same command again to resume"
    exit 1
  fi
  touch "${run_dir}/DONE"
  echo "== done"
  exit 0
fi
for stage in ingest recall read judge report; do
  echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) stage ${stage}"
  rc=0
  "${python}" -m memtrunk_benchmarks.qa_bench "$@" --stages "${stage}" --out "${run_dir}" --resume || rc=$?
  if [ "${rc}" -eq 20 ]; then
    write_refusal "stage ${stage} was refused by the reuse guard: the reasons are in ${log}
$(refused_message)"
    echo "== stage ${stage} refused by the reuse guard (status 20): no more stages"
    refused_message
    exit 20
  elif [ "${rc}" -ne 0 ]; then
    echo "== stage ${stage} failed: run the same command again to resume"
    exit 1
  fi
done
touch "${run_dir}/DONE"
echo "== done"
