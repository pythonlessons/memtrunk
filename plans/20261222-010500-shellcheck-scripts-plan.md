# Plan: run shellcheck on the nine shell scripts

**Issue:** https://github.com/pythonlessons/memtrunk/issues/47
**Autonomy:** L3
**Branch:** chore/shellcheck-scripts (Phase 2: fix/wheel-smoke-grep-race)

## Phase 1: fix findings in the eight unprotected scripts

- **Risk:** LOW
- **Files-touched:**
  - memtrunk_benchmarks/run_qa.sh
  - benchmarks/_shared/fetch_dataset.sh
  - benchmarks/_shared/run_benchmark.sh
  - benchmarks/locomo/run.sh
  - benchmarks/locomo/scripts/fetch_dataset.sh
  - benchmarks/longmemeval/run.sh
  - benchmarks/longmemeval/run_sharded.sh
  - benchmarks/longmemeval/scripts/fetch_dataset.sh
  - CHANGELOG.md
- **Parallel-safe:** yes
- **Leaves system working:** YES
- **Acceptance criteria:**
  - CHECK: run `shellcheck` on the eight scripts. EXPECT: no finding, or a disable line with a reason.
  - CHECK: run `bash -n` on each changed script. EXPECT: exit 0.
  - The behavior of each script is unchanged.

## Phase 2: scripts/wheel_smoke.sh (separate pull request, only if it has real findings)

- **Risk:** MEDIUM
- **Files-touched:**
  - scripts/wheel_smoke.sh
  - CHANGELOG.md
- **Parallel-safe:** yes
- **Leaves system working:** YES
- **Acceptance criteria:**
  - CHECK: run `shellcheck scripts/wheel_smoke.sh`. EXPECT: no finding, or a disable line with a reason.
  - CI passes, including the jobs that run the script.
