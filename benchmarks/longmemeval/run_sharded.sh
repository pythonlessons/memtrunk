#!/usr/bin/env bash
# Run one LongMemEval preset as N shards at the same time, then join the shards into one run.
#
#   run_sharded.sh --config FILE --preset llm --runs-dir DIR --shards 6 --yes \
#       --cost-ceiling-usd X [--max-total-tokens T] [--auto-merge] [OPTIONS]
#   run_sharded.sh --merge --config FILE --preset llm --runs-dir DIR --shards 6 [OPTIONS]
#   run_sharded.sh --merge ... --shards 6 --without-shards 4 [OPTIONS]
#   run_sharded.sh --stop --preset llm --runs-dir DIR --shards 6
#
# The first form starts N detached supervisors. Supervisor I runs "run.sh --shard I/N --yes" until
# the shard is finished, with at most --tries starts (default 6) and --pause seconds between them
# (default 60). run.sh resumes an unfinished shard, so a restart repeats no finished question.
# The second form waits until every shard is finished, joins them (run.sh --merge-shards N), then
# exports and verifies the joined run. --auto-merge starts that second form detached as well.
# --merge --without-shards I [J ...] does not wait for the named shards. They must be unfinished.
# The merge makes a partial run of the other shards, and the run carries a label that says so.
# Other options (--config, --results-dir, --data-dir, --allow-dirty, ...) go to every run.sh call.
# The start needs --yes, because the run is paid: run "run.sh --config FILE --preset llm" once, read
# the estimate and answer n. It also needs --cost-ceiling-usd X. A watcher sums the cost of all
# shards every --watch-interval seconds (default 60). When the sum passes X it stops every shard.
# The config needs price_in and price_out for the reader and the judge. --max-total-tokens T goes
# to each shard, so N shards allow N x T tokens. It does not count the summarizer calls of the
# ingest. Set a spend limit on the key too: it is the only hard limit.
#
# The watcher writes LOGS/watch.heartbeat each time it looks. A supervisor reads its age before each
# start of a shard. When the watcher is gone or the file is older than three looks and 30 s, the
# supervisor writes LOGS/STOP and does not start. A smoke run needs no watcher. The guard does not
# stop a shard that already runs. After a long sleep of the computer, remove LOGS/STOP and start again.
#
# The watcher sees the summarizer calls of a case only after the whole case is ingested. Up to one
# case for each shard is unseen when the sum passes X. A case that a restart repeats is never
# counted: the worst case is --tries x N repeated cases. So the real total can pass X.
#
# --stop makes LOGS/STOP first, so that no supervisor restarts a shard, then stops the chains of
# the N shards of this commit and preset, and no other chain in RUNS_DIR. A shard does not start
# its chain while LOGS/STOP exists. Run the same start command again to resume (remove LOGS/STOP).
#
# Files in LOGS (default RUNS_DIR/shard-logs): shard-I.log, shard-I.pid, watch.log, watch.heartbeat,
# and one marker
# for each shard: shard-I.finished, shard-I.failed, shard-I.stopped or shard-I.refused.
# Before the start form runs anything, it checks every shard in the foreground and in order with
# "run.sh --shard I/N --reuse-check". When the reuse guard would refuse a shard, the start form
# prints the refusal of the first refused shard and exits with status 20. It starts no watcher, no
# supervisor and no run. A check that fails in another way ends the start with status 1.
# When run.sh exits with status 20 during a run, the reuse guard refused the shard. The supervisor
# prints the reason, writes shard-I.refused and does not retry. The supervisor and the --merge form
# then exit with status 20, unless a shard failed: a failure keeps status 1. The --merge form prints
# the reason of each refused shard. Other shards go on. Run the start command again with
# --reuse never or --reuse partial, or change the request.
# --dry-run prints the commands and starts nothing.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
run_sh="${here}/run.sh"
self_path="${here}/$(basename "$0")"

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print } /^set -/ { exit }' "$0"
}

die() {
  echo "run_sharded.sh: $*" >&2
  exit 2
}

refused_status=20
reason_lines=6
preset=""
runs=""
count=""
logs=""
data_dir=""
tries="${SHARD_TRIES:-6}"
pause="${SHARD_PAUSE:-60}"
watch_every="${SHARD_WATCH:-60}"
ceiling=""
tokens=""
stop=0
watch=0
merge=0
without=()
auto_merge=0
dry_run=0
smoke=0
yes=0
supervise=""
forward=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    -h | --help)
      usage
      exit 0
      ;;
    --preset | --runs-dir | --shards | --logs-dir | --data-dir | --tries | --pause | --supervise | \
      --cost-ceiling-usd | --watch-interval | --max-total-tokens)
      [ "$#" -ge 2 ] || die "$1 needs a value"
      case "$1" in
        --preset) preset="$2" ;;
        --runs-dir) runs="$2" ;;
        --shards) count="$2" ;;
        --logs-dir) logs="$2" ;;
        --data-dir) data_dir="$2" ;;
        --tries) tries="$2" ;;
        --pause) pause="$2" ;;
        --supervise) supervise="$2" ;;
        --cost-ceiling-usd) ceiling="$2" ;;
        --watch-interval) watch_every="$2" ;;
        --max-total-tokens) tokens="$2"; forward+=("$1" "$2") ;;
      esac
      shift 2
      ;;
    --merge) merge=1; shift ;;
    --without-shards)
      shift
      while [ "$#" -gt 0 ]; do
        case "$1" in '' | *[!0-9]*) break ;; esac
        without+=("$1")
        shift
      done
      [ "${#without[@]}" -gt 0 ] || die "--without-shards needs the numbers of the shards to leave out"
      ;;
    --stop) stop=1; shift ;;
    --watch) watch=1; shift ;;
    --new) die "--new is not supported: the shards of one run need one run id per commit and preset" ;;
    --auto-merge) auto_merge=1; shift ;;
    --dry-run) dry_run=1; shift ;;
    --smoke) smoke=1; forward+=("$1"); shift ;;
    --yes) yes=1; shift ;;
    *) forward+=("$1"); shift ;;
  esac
done

[ -n "${runs}" ] || die "--runs-dir DIR is required"
[ -n "${logs}" ] || logs="${runs}/shard-logs"

[ -n "${preset}" ] || die "--preset NAME is required (for example llm)"
case "${count}" in
  '' | *[!0-9]*) die "--shards N is required: a whole number of 2 or more" ;;
esac
[ "${count}" -ge 2 ] || die "--shards N is required: a whole number of 2 or more"
case "${tries}${pause}${watch_every}${tokens}" in *[!0-9]*) die "--tries, --pause, --watch-interval and --max-total-tokens are whole numbers" ;; esac
case "${ceiling}" in
  '' | *[!0-9.]* | *.*.* | . ) [ -z "${ceiling}" ] || die "--cost-ceiling-usd is a number of USD, for example 150" ;;
esac
[ -z "${data_dir}" ] || forward+=(--data-dir "${data_dir}")
[ "${#without[@]}" -eq 0 ] || [ "${merge}" = 1 ] || die "--without-shards works with --merge only"
for index in ${without[@]+"${without[@]}"}; do
  { [ "${index}" -ge 1 ] && [ "${index}" -le "${count}" ]; } ||
    die "--without-shards names shard ${index}: the run has ${count} shards"
done
[ "${#without[@]}" -eq 0 ] ||
  [ "$(printf '%s\n' "${without[@]}" | sort -u | wc -l | tr -d ' ')" = "${#without[@]}" ] ||
  die "--without-shards names a shard twice"

if [ "${stop}" = 1 ]; then
  if [ "${dry_run}" = 1 ]; then
    echo "write ${logs}/STOP"
    echo "bash ${run_sh} --preset ${preset} --runs-dir ${runs} --stop-shards ${count}"
    exit 0
  fi
  # The STOP file comes first: a supervisor that finds it does not restart the shard.
  mkdir -p "${logs}"
  echo "stopped by run_sharded.sh --stop" >"${logs}/STOP"
  bash "${run_sh}" --preset "${preset}" --runs-dir "${runs}" --stop-shards "${count}" || true
  echo "no shard restarts while ${logs}/STOP exists. Remove it, then run the start command again to resume."
  exit 0
fi

# The arguments that every run.sh call gets.
common=(--preset "${preset}" --runs-dir "${runs}" ${forward[@]+"${forward[@]}"} --yes)

# The same arguments as this script got, for a detached call of this script.
watch_args=()
[ -z "${ceiling}" ] || watch_args=(--cost-ceiling-usd "${ceiling}")
self=(--preset "${preset}" --runs-dir "${runs}" --shards "${count}" --logs-dir "${logs}"
  --tries "${tries}" --pause "${pause}" --watch-interval "${watch_every}"
  ${watch_args[@]+"${watch_args[@]}"} ${forward[@]+"${forward[@]}"})

# The spend watcher is a run.sh mode: it reads the prices of the config and the rows of the shards.
watcher=(--watch-spend "${ceiling:-0}" --shard-count "${count}" --stop-file "${logs}/STOP"
  --watch-interval "${watch_every}")

print_limits() {
  echo "limits for ${count} shards:"
  if [ -n "${tokens}" ]; then
    echo "  --max-total-tokens ${tokens} applies to each shard: ${count} x ${tokens} = $((count * tokens)) tokens at most for the reader and the judge."
  else
    echo "  no --max-total-tokens: the reader and judge tokens have no ceiling."
  fi
  echo "  WARNING: --max-total-tokens does not count the summarizer calls of the ingest. In llm mode they can cost more than the reader and the judge."
  echo "  The watcher sees the summarizer calls of a case only after the whole case is ingested, and never sees a case that a restart repeats. Up to ${count} cases are unseen at once, and the worst case of the restarts is ${tries} x ${count} repeated cases."
  if [ -n "${ceiling}" ]; then
    echo "  --cost-ceiling-usd ${ceiling}: a watcher sums the cost of all shards every ${watch_every} s and stops them when the sum passes it. Calls in flight still finish."
  fi
  echo "  Set a spend limit on the key at the provider too: it is the only hard limit."
}

detach() {
  # Start "$@" in a new session, so the harness or the terminal cannot stop it with its process group.
  python3 -c 'import os,sys; os.fork() and sys.exit(0); os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' "$@"
}

alive() {
  local pid
  pid="$(cat "$1" 2>/dev/null || true)"
  [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null
}

# The watcher writes ${logs}/watch.heartbeat each time it looks. A paid start needs a heartbeat that is
# not older than three looks and 30 s. Without a watcher nothing would stop the spend.
watcher_alive() {
  python3 -c 'import os,sys,time; sys.exit(0 if time.time() - os.path.getmtime(sys.argv[1]) <= float(sys.argv[2]) else 1)' \
    "${logs}/watch.heartbeat" "$((3 * watch_every + 30))" 2>/dev/null
}

# The first lines of the REUSE_REFUSED file that a refusal of shard $1 left in its run directory.
# A file that is older than the pid file of this start is from an earlier start and does not count.
# No file gives no output.
refusal_reason() {
  local marker="" candidate
  for candidate in "${runs}"/*-"${preset}"-shard"$1"of"${count}"/REUSE_REFUSED \
    "${runs}"/*-"${preset}"-shard"$1"of"${count}"-*/REUSE_REFUSED; do
    [ -f "${candidate}" ] || continue
    if [ -z "${marker}" ] || [ "${candidate}" -nt "${marker}" ]; then
      marker="${candidate}"
    fi
  done
  if [ -n "${marker}" ] && [ ! "${logs}/shard-$1.pid" -nt "${marker}" ]; then
    head -n "${reason_lines}" "${marker}"
  fi
}

# The reuse check of every shard, in order, before anything starts. The runner makes no model call
# and writes nothing in this mode. Status 20 is a refusal. Any other failure ends the start with 1.
check_reuse() {
  local index rc output first="" refused=0
  for index in $(seq 1 "${count}"); do
    rc=0
    output="$(bash "${run_sh}" "${common[@]}" --shard "${index}/${count}" --reuse-check 2>&1 >/dev/null)" || rc=$?
    if [ "${rc}" -eq "${refused_status}" ]; then
      refused=$((refused + 1))
      [ -n "${first}" ] || first="${output}"
    elif [ "${rc}" -ne 0 ]; then
      echo "${output}" >&2
      echo "run_sharded.sh: the reuse check of shard ${index} failed with status ${rc}: nothing was started" >&2
      exit 1
    fi
  done
  [ "${refused}" -gt 0 ] || return 0
  echo "${first}" >&2
  echo "run_sharded.sh: ${refused} of ${count} shards would be refused by the reuse guard: nothing was started" >&2
  echo "run_sharded.sh: run the start command again with --reuse never or --reuse partial, or change the request" >&2
  exit "${refused_status}"
}

supervise_shard() {
  local index="$1" attempt=0 rc
  echo $$ >"${logs}/shard-${index}.pid"
  while :; do
    if [ -e "${logs}/STOP" ]; then
      echo "$(date -u +%FT%TZ) shard ${index}: the STOP file exists, no more starts"
      touch "${logs}/shard-${index}.stopped"
      return 1
    fi
    if [ -n "${ceiling}" ] && [ "${smoke}" = 0 ] && ! watcher_alive; then
      echo "$(date -u +%FT%TZ) shard ${index}: the spend watcher is not running, no more starts"
      echo "the spend watcher is not running: no heartbeat in ${logs}/watch.heartbeat" >"${logs}/STOP"
      touch "${logs}/shard-${index}.stopped"
      return 1
    fi
    attempt=$((attempt + 1))
    echo "$(date -u +%FT%TZ) shard ${index}: start ${attempt} of ${tries}"
    rc=0
    bash "${run_sh}" "${common[@]}" --stop-file "${logs}/STOP" --shard "${index}/${count}" || rc=$?
    if [ "${rc}" -eq 0 ]; then
      echo "$(date -u +%FT%TZ) shard ${index}: finished"
      touch "${logs}/shard-${index}.finished"
      return 0
    fi
    if [ "${rc}" -eq "${refused_status}" ]; then
      echo "$(date -u +%FT%TZ) shard ${index}: refused by the reuse guard: no retry"
      refusal_reason "${index}"
      touch "${logs}/shard-${index}.refused"
      return "${refused_status}"
    fi
    if [ "${attempt}" -ge "${tries}" ]; then
      echo "$(date -u +%FT%TZ) shard ${index}: failed after ${tries} starts"
      touch "${logs}/shard-${index}.failed"
      return 1
    fi
    sleep "${pause}"
  done
}

left_out() {
  local index
  for index in ${without[@]+"${without[@]}"}; do
    [ "${index}" != "$1" ] || return 0
  done
  return 1
}

# What the marker files of a shard say: finished, refused, ended (failed or stopped) or nothing.
shard_state() {
  if [ -e "${logs}/shard-$1.finished" ]; then
    echo finished
  elif [ -e "${logs}/shard-$1.refused" ]; then
    echo refused
  elif [ -e "${logs}/shard-$1.failed" ] || [ -e "${logs}/shard-$1.stopped" ]; then
    echo ended
  fi
}

wait_for_shards() {
  local index done_count refused_count state
  while :; do
    done_count=0
    refused_count=0
    for index in $(seq 1 "${count}"); do
      if left_out "${index}"; then
        continue
      fi
      state="$(shard_state "${index}")"
      if [ -z "${state}" ] && ! alive "${logs}/shard-${index}.pid"; then
        # A supervisor can end between the first read and the pid check, so a dead one gets a second read.
        state="$(shard_state "${index}")"
        if [ -z "${state}" ]; then
          echo "run_sharded.sh: the supervisor of shard ${index} is not running" >&2
          return 1
        fi
      fi
      case "${state}" in
        finished) done_count=$((done_count + 1)) ;;
        refused) refused_count=$((refused_count + 1)) ;;
        ended)
          echo "run_sharded.sh: shard ${index} did not finish: see ${logs}/shard-${index}.log" >&2
          return 1
          ;;
      esac
    done
    if [ "$((done_count + refused_count))" -ge "$((count - ${#without[@]}))" ]; then
      [ "${refused_count}" -gt 0 ] || return 0
      for index in $(seq 1 "${count}"); do
        [ "$(shard_state "${index}")" = refused ] || continue
        echo "run_sharded.sh: shard ${index} was refused by the reuse guard: see ${logs}/shard-${index}.log" >&2
        refusal_reason "${index}" | while IFS= read -r line; do echo "  ${line}" >&2; done
      done
      echo "run_sharded.sh: ${refused_count} of ${count} shards refused" >&2
      return "${refused_status}"
    fi
    sleep "${pause}"
  done
}

if [ -n "${supervise}" ]; then
  mkdir -p "${logs}"
  rc=0
  supervise_shard "${supervise}" || rc=$?
  exit "${rc}"
fi

if [ "${watch}" = 1 ]; then
  exec bash "${run_sh}" "${common[@]}" "${watcher[@]}"
fi

if [ "${merge}" = 1 ]; then
  if [ "${dry_run}" = 1 ]; then
    left=""
    [ "${#without[@]}" -eq 0 ] || left=" --without-shards ${without[*]}"
    echo "wait for ${logs}/shard-{1..${count}}.finished${left:+ (the named shards are left out)}"
    echo "bash ${run_sh} ${common[*]} --merge-shards ${count}${left}"
    exit 0
  fi
  wait_for_shards
  exec bash "${run_sh}" "${common[@]}" --merge-shards "${count}" \
    ${without[@]+--without-shards "${without[@]}"}
fi

if [ "${dry_run}" = 1 ]; then
  print_limits
  for index in $(seq 1 "${count}"); do
    echo "check first, in the foreground: bash ${run_sh} ${common[*]} --shard ${index}/${count} --reuse-check"
  done
  [ -z "${ceiling}" ] || echo "detach first: bash ${self_path} --watch ${self[*]}  >> ${logs}/watch.log"
  [ -z "${ceiling}" ] || echo "  the watcher: bash ${run_sh} ${common[*]} ${watcher[*]}"
  for index in $(seq 1 "${count}"); do
    echo "detach: bash ${self_path} --supervise ${index} ${self[*]}  >> ${logs}/shard-${index}.log"
    echo "  each try: bash ${run_sh} ${common[*]} --stop-file ${logs}/STOP --shard ${index}/${count}"
  done
  [ "${auto_merge}" = 0 ] || echo "detach: bash ${self_path} --merge ${self[*]}  >> ${logs}/merge.log"
  exit 0
fi

[ "${yes}" = 1 ] || [ "${smoke}" = 1 ] ||
  die "--yes is required: this starts ${count} paid runs. Run run.sh --preset ${preset} once to read the estimate and answer n"
[ -n "${ceiling}" ] || [ "${smoke}" = 1 ] ||
  die "--cost-ceiling-usd X is required: it is the limit of the spend of all ${count} shards, in USD"
mkdir -p "${logs}"
[ ! -e "${logs}/STOP" ] || die "${logs}/STOP exists: remove it to start"
for index in $(seq 1 "${count}"); do
  ! alive "${logs}/shard-${index}.pid" || die "the supervisor of shard ${index} is running"
  rm -f "${logs}/shard-${index}".{pid,finished,failed,stopped,refused}
done
if [ -n "${ceiling}" ]; then
  # The watcher needs a price for the reader and the judge. Find out before the shards start.
  rc=0
  bash "${run_sh}" "${common[@]}" "${watcher[@]}" --watch-once || rc=$?
  [ "${rc}" != 4 ] ||
    die "the shard runs that exist already cost more than --cost-ceiling-usd ${ceiling}: raise it, or remove those runs"
  [ "${rc}" = 0 ] ||
    die "the spend watcher cannot start: the config needs price_in and price_out above zero for the reader and the judge"
fi
if [ "${smoke}" = 0 ]; then
  # One download for all shards: the supervisors would otherwise fetch the file at the same time.
  fetch_args=()
  [ -z "${data_dir}" ] || fetch_args=(--dir "${data_dir}")
  bash "${here}/scripts/fetch_dataset.sh" ${fetch_args[@]+"${fetch_args[@]}"}
fi
check_reuse
print_limits
if [ -n "${ceiling}" ]; then
  # The watcher starts first. The supervisors refuse a paid start until its heartbeat file exists.
  rm -f "${logs}/watch.heartbeat"
  detach bash "${self_path}" --watch "${self[@]}" >>"${logs}/watch.log" 2>&1 </dev/null
  for _ in $(seq 1 "${SHARD_WATCH_START_WAIT:-120}"); do
    [ ! -e "${logs}/watch.heartbeat" ] || break
    sleep 1
  done
  if [ ! -e "${logs}/watch.heartbeat" ]; then
    echo "the spend watcher did not start: no heartbeat in ${logs}/watch.heartbeat" >"${logs}/STOP"
    die "the spend watcher did not start: see ${logs}/watch.log"
  fi
fi
for index in $(seq 1 "${count}"); do
  detach bash "${self_path}" --supervise "${index}" "${self[@]}" >>"${logs}/shard-${index}.log" 2>&1 </dev/null
done
# A supervisor writes its pid file when its shell starts, which is late on a loaded host. Without the pid file
# the join takes the supervisor for a dead one. A pid file is enough: the shard may be finished already.
for index in $(seq 1 "${count}"); do
  for _ in $(seq 1 "${SHARD_SUPERVISOR_START_WAIT:-120}"); do
    [ ! -s "${logs}/shard-${index}.pid" ] || break
    sleep 1
  done
  if [ ! -s "${logs}/shard-${index}.pid" ]; then
    echo "the supervisor of shard ${index} did not start: no pid in ${logs}/shard-${index}.pid" >"${logs}/STOP"
    die "the supervisor of shard ${index} did not start: see ${logs}/shard-${index}.log"
  fi
done
echo "started ${count} shards. Logs: ${logs}"
if [ "${auto_merge}" = 1 ]; then
  detach bash "${self_path}" --merge "${self[@]}" >>"${logs}/merge.log" 2>&1 </dev/null
  echo "the join and the export start by themselves: ${logs}/merge.log"
else
  echo "when every shard is finished, run: bash ${self_path} --merge ${self[*]}"
fi
