#!/usr/bin/env bash
# Build the wheel, install it in a new virtual environment and run the shipped entry points.
# Python runs from a directory outside the source tree, so a pass proves the wheel is complete.
# Set WHEEL_SMOKE_PYTHON to choose the interpreter version of the new environment (default 3.14).
# The hook steps run with an empty home and with the model hub offline, so they make no network call.
# Set MEMTRUNK_SMOKE_DENSE=1 to add a stage that runs hybrid recall with the real model. That stage
# uses the model cache in MEMORY_LOCAL_EMBEDDER_CACHE_DIR, and it downloads the model when unset.
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
tmp_root="${TMPDIR:-/tmp}"
work=$(mktemp -d "${tmp_root%/}/memtrunk-wheel-smoke.XXXXXX")
service_pid=""
cleanup() {
  if [ -n "${service_pid}" ]; then kill "${service_pid}" 2>/dev/null || true; fi
  rm -rf "${work}"
}
trap cleanup EXIT

step() { printf '\n== %s\n' "$1"; }

step "build the wheel"
(cd "${repo_root}" && uv build --wheel --out-dir "${work}/dist")
shopt -s nullglob
wheels=("${work}"/dist/*.whl)
shopt -u nullglob
if [ "${#wheels[@]}" -ne 1 ]; then
  echo "expected one wheel, found ${#wheels[@]}" >&2
  exit 1
fi

step "install the wheel in a new virtual environment"
uv venv --quiet --python "${WHEEL_SMOKE_PYTHON:-3.14}" "${work}/venv"
uv pip install --quiet --python "${work}/venv/bin/python" "${wheels[0]}"
py="${work}/venv/bin/python"
memtrunk="${work}/venv/bin/memtrunk"

mkdir "${work}/run" "${work}/config" "${work}/target"
cd "${work}/run"
export MEMTRUNK_CONFIG_DIR="${work}/config"
export MEMTRUNK_MEMORY_EXTENSIONS=off

step "check that the packages come from the new environment"
"${py}" - "${work}/venv" <<'PY'
import sys
from pathlib import Path

import embedder_service
import memtrunk_benchmarks
import memtrunk_memory

env = Path(sys.argv[1]).resolve()
print(f"python {sys.version.split()[0]}")
for module in (memtrunk_memory, embedder_service, memtrunk_benchmarks):
    path = Path(module.__file__).resolve()
    if not path.is_relative_to(env):
        sys.exit(f"{module.__name__} loads from {path}, outside {env}")
    print(f"{module.__name__}: ok")
PY

step "check that no top-level benchmarks package ships"
if "${py}" -c "import benchmarks" 2>/dev/null; then
  echo "the wheel ships a top-level benchmarks package" >&2
  exit 1
fi

step "memtrunk --help"
"${memtrunk}" --help >/dev/null

step "memtrunk hooks install --dry-run"
"${memtrunk}" hooks install --client claude-code --dry-run --target-dir "${work}/target" >/dev/null
if [ -n "$(ls -A "${work}/target")" ]; then
  echo "hooks install --dry-run wrote files" >&2
  exit 1
fi

step "memtrunk_benchmarks.locomo_bench --smoke"
"${py}" -m memtrunk_benchmarks.locomo_bench --smoke

step "memtrunk_benchmarks.longmemeval_bench --smoke"
"${py}" -m memtrunk_benchmarks.longmemeval_bench --smoke

step "memtrunk_benchmarks.scale_bench --smoke"
"${py}" -m memtrunk_benchmarks.scale_bench --smoke

step "memtrunk_benchmarks.qa_bench --smoke"
for benchmark in longmemeval locomo; do "${py}" -m memtrunk_benchmarks.qa_bench --benchmark "${benchmark}" --smoke >/dev/null; done

step "memtrunk_benchmarks.qa_bench --smoke --consolidate"
"${py}" -m memtrunk_benchmarks.qa_bench --benchmark locomo --smoke --consolidate >/dev/null

smoke_home="${work}/home"
mkdir "${smoke_home}"

# The command prefix for a user with an empty home and a clean environment. HF_HUB_OFFLINE stays on.
offline_env=(env -i PATH="${PATH}" HOME="${smoke_home}" HF_HUB_OFFLINE=1 MEMTRUNK_MEMORY_EXTENSIONS=off)

# Run a command with that prefix. A background service starts with "offline_env" and not with this
# function, so that "$!" is the service and not a subshell.
offline() {
  "${offline_env[@]}" "$@"
}

# The command that "hooks install" wrote for a hook, as words, from the settings file of a client.
hook_command() {
  "${py}" - "${client_dir}/.claude/settings.json" "$1" <<'PY'
import json
import sys

settings = json.load(open(sys.argv[1]))
print(next(
    hook["command"]
    for groups in settings["hooks"].values()
    for group in groups
    for hook in group["hooks"]
    if f" hook {sys.argv[2]} " in hook["command"]
))
PY
}

run_hook() {
  local name=$1
  shift
  eval "set -- $(hook_command "${name}") \"\$@\""
  offline "$@" < /dev/null
}

check_status_line() {
  if ! grep -qx "$2" <<<"$1"; then
    printf 'memtrunk status has no line "%s":\n%s\n' "$2" "$1" >&2
    exit 1
  fi
}

step "memtrunk hooks install, then the written capture-turn and recall hooks"
client_dir="${work}/client"
data_dir="${work}/memory-data"
mkdir "${client_dir}"
offline "${memtrunk}" hooks install --client claude-code --no-model-download \
  --target-dir "${client_dir}" --data-dir "${data_dir}" --command "${memtrunk}"
turn="The quokka enrolled in the zephyr cartography seminar on Tuesday."
run_hook capture-turn --session-id smoke-capture --project /smoke --role user --content "${turn}"
recalled=$(run_hook recall --session-id smoke-recall --project /smoke \
  --query "zephyr cartography quokka" --raw)
if ! grep -qF -- "${turn}" <<<"${recalled}"; then
  printf 'recall did not return the turn:\n%s\n' "${recalled}" >&2
  exit 1
fi
printf 'recalled: %s\n' "$(printf '%s\n' "${recalled}" | grep -F -- "${turn}")"

step "memtrunk status"
status=$(offline "${memtrunk}" status --data-dir "${data_dir}")
printf '%s\n' "${status}"
check_status_line "${status}" "denseLive: false"
check_status_line "${status}" "modelCached: false"
check_status_line "${status}" "selection: off, the local embedding model is not installed"

step "the warm service answers a hook from the installed wheel"
# The service starts by hand with the stub embedder, because the smoke has no model in its cache.
if ! grep -q memtrunk_launcher "${memtrunk}"; then
  echo "the memtrunk command is not the launcher" >&2
  exit 1
fi
service_data="${work}/service-data"
mkdir "${service_data}"
stub=(MEMORY_EMBEDDING_PROVIDER=fake MEMORY_LOCAL_SELECTION=off MEMORY_LOCAL_SERVICE_IDLE_MINUTES=1)
offline "${stub[@]}" "${memtrunk}" hook capture-turn --data-dir "${service_data}" \
  --session-id smoke-service --project /smoke --role user --content "${turn}" < /dev/null
"${offline_env[@]}" "${stub[@]}" "${py}" -P -m memtrunk_memory.local_service \
  --data-dir "${service_data}" --user-id local-user > "${work}/service.out" 2>&1 &
service_pid=$!
for _ in $(seq 1 120); do
  if status=$(offline "${stub[@]}" "${memtrunk}" status --data-dir "${service_data}") &&
    grep -qx "service: running" <<<"${status}"; then
    break
  fi
  sleep 0.5
done
status=$(offline "${stub[@]}" "${memtrunk}" status --data-dir "${service_data}")
printf '%s\n' "${status}"
check_status_line "${status}" "service: running"
served=$(offline "${stub[@]}" "${memtrunk}" hook recall --data-dir "${service_data}" \
  --session-id smoke-service-recall --project /smoke --query "zephyr cartography quokka" --raw < /dev/null)
if ! grep -qF -- "${turn}" <<<"${served}"; then
  printf 'the service did not recall the turn:\n%s\n' "${served}" >&2
  cat "${work}/service.out" >&2
  exit 1
fi
offline "${stub[@]}" "${memtrunk}" service stop --data-dir "${service_data}"
wait "${service_pid}" || true
service_pid=""
status=$(offline "${stub[@]}" "${memtrunk}" status --data-dir "${service_data}")
check_status_line "${status}" "service: not running"

step "a hook with an empty model cache makes no network call"
empty_home="${work}/empty-home"
mkdir "${empty_home}"
# The hub may be reached here, but the endpoint is a closed local port, so a download would fail.
env -i PATH="${PATH}" HOME="${empty_home}" HF_ENDPOINT="http://127.0.0.1:9" \
  MEMTRUNK_MEMORY_EXTENSIONS=off \
  "${memtrunk}" hook recall --data-dir "${work}/empty-data" --session-id smoke-empty \
  --project /smoke --query "empty cache" < /dev/null 2> "${work}/empty-cache.stderr"
if [ "$(wc -l < "${work}/empty-cache.stderr" | tr -d ' ')" -ne 1 ]; then
  echo "a hook with an empty cache did not print exactly one stderr line:" >&2
  cat "${work}/empty-cache.stderr" >&2
  exit 1
fi
cat "${work}/empty-cache.stderr"
if [ -n "$(find "${empty_home}" \( -name models -o -path '*/.cache/huggingface' \) -print)" ]; then
  echo "a hook created a model cache directory" >&2
  exit 1
fi

step "memtrunk hooks install --client codex updates an old config"
codex_dir="${work}/codex"
mkdir -p "${codex_dir}/.codex"
cat > "${codex_dir}/.codex/config.toml" <<'TOML'
notify = ["memtrunk","hook","capture-turn"]

[mcp_servers.memtrunk]
command = "memtrunk"
args = ["mcp"]
TOML
offline "${memtrunk}" hooks install --client codex --no-model-download \
  --target-dir "${codex_dir}" --data-dir "${data_dir}" --command memtrunk
"${py}" - "${codex_dir}/.codex/config.toml" "${data_dir}" <<'PY'
import sys
import tomllib

config = tomllib.load(open(sys.argv[1], "rb"))
data_dir = sys.argv[2]
assert config["notify"] == ["memtrunk", "hook", "capture-turn", "--data-dir", data_dir], config
server = config["mcp_servers"]["memtrunk"]
assert server["args"] == ["mcp", "--data-dir", data_dir], server
PY
second=$(offline "${memtrunk}" hooks install --client codex --no-model-download \
  --target-dir "${codex_dir}" --data-dir "${data_dir}" --command memtrunk 2>&1)
printf '%s\n' "${second}"
case "${second}" in
  *unchanged*) ;;
  *) echo "a second codex install did not say unchanged" >&2; exit 1 ;;
esac

if [ "${MEMTRUNK_SMOKE_DENSE:-0}" = "1" ]; then
  step "dense stage: hybrid recall with the real model"
  if [ -z "${MEMORY_LOCAL_EMBEDDER_CACHE_DIR:-}" ]; then
    env -i PATH="${PATH}" HOME="${smoke_home}" MEMTRUNK_MEMORY_EXTENSIONS=off \
      "${memtrunk}" model fetch
  fi
  # The hooks and the warm service use this one command prefix, so their environments are equal.
  offline_env+=(${MEMORY_LOCAL_EMBEDDER_CACHE_DIR:+"MEMORY_LOCAL_EMBEDDER_CACHE_DIR=${MEMORY_LOCAL_EMBEDDER_CACHE_DIR}"})
  client_dir="${work}/dense-client"
  data_dir="${work}/dense-data"
  mkdir "${client_dir}" "${data_dir}"
  offline "${memtrunk}" hooks install --client claude-code --no-model-download \
    --target-dir "${client_dir}" --data-dir "${data_dir}" --command "${memtrunk}"
  # A hook that searches in its own process waits only a short time for the model, then it searches
  # without vectors. The warm service loads the model before it answers, so the model load time does
  # not decide the result. A hook also waits only a short time for the service, so the service must
  # answer one recall in that time.
  "${offline_env[@]}" "${py}" -P -m memtrunk_memory.local_service --data-dir "${data_dir}" \
    --user-id local-user > "${work}/dense-service.out" 2>&1 &
  service_pid=$!
  # Print what failed, the last output, the status and the service log, then stop.
  dense_failed() {
    printf '%s\n%s\n' "$1" "$2" >&2
    offline "${memtrunk}" status --data-dir "${data_dir}" >&2 || true
    cat "${work}/dense-service.out" >&2
    exit 1
  }
  # This limit is longer than the time that the service gives the model to load.
  deadline=$((SECONDS + 150))
  until status=$(offline "${memtrunk}" status --data-dir "${data_dir}" 2>&1) &&
    grep -qx "service: running" <<<"${status}"; do
    if [ "${SECONDS}" -ge "${deadline}" ]; then
      dense_failed "the warm service did not start:" "${status}"
    fi
    sleep 0.5
  done
  turn="My dog Biscuit loves chasing tennis balls in the garden."
  run_hook capture-turn --session-id dense-capture --project /dense --role user --content "${turn}"
  # The service gives the turn its vector after the capture reply. Each recall that the service
  # answers also starts that work, so a repeated recall finds the turn.
  # A hook with no usable answer from the service searches in its own process. An error reply is
  # one such case, and the hook then says that the service did not answer. The loop rejects that
  # attempt. Some cases print no message, so the loop also needs the service log line of a recall
  # that no time limit cancelled. A service that stopped can leave that line, so it must still run.
  deadline=$((SECONDS + 60))
  until recalled=$(run_hook recall --session-id dense-recall --project /dense \
    --query "Which pet enjoys fetching toys outdoors?" --raw 2> "${work}/recall.err") &&
    grep -qF -- "${turn}" <<<"${recalled}" &&
    ! grep -q 'the warm service did not answer' "${work}/recall.err" &&
    grep -q 'recall timing mcp .* cancel=0 ' "${work}/dense-service.out" &&
    kill -0 "${service_pid}" 2>/dev/null; do
    if [ "${SECONDS}" -ge "${deadline}" ]; then
      cat "${work}/recall.err" >&2
      dense_failed "the warm service did not recall the turn:" "${recalled}"
    fi
    sleep 0.5
  done
  cat "${work}/recall.err" >&2
  printf 'recalled: %s\n' "$(printf '%s\n' "${recalled}" | grep -F -- "${turn}")"
  offline "${memtrunk}" service stop --data-dir "${data_dir}"
  wait "${service_pid}" || true
  service_pid=""
  status=$(offline "${memtrunk}" status --data-dir "${data_dir}")
  printf '%s\n' "${status}"
  check_status_line "${status}" "denseLive: true"
  check_status_line "${status}" "selection: on, artifact source: bundled"
  telemetry_files=$(find "${smoke_home}" \( -name DeveloperTools -o -name .onnxruntime \))
  if [ -n "${telemetry_files}" ]; then
    printf 'ONNX Runtime wrote telemetry files in the home directory:\n%s\n' "${telemetry_files}" >&2
    exit 1
  fi
  echo "WHEEL SMOKE OK: hybrid recall live"
fi

printf '\nWHEEL SMOKE OK\n'
