## Plan: Raise benchmark subprocess test limits and fix the h2 comment

Benchmark subprocess tests get one time limit of 300 seconds. The comment on the httpx dependency then states the real use of h2. One phase covers both issues.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/147
**Batch:** https://github.com/pythonlessons/memtrunk/issues/147, https://github.com/pythonlessons/memtrunk/issues/220
**Worktree:** `.claude/worktrees/benchmark-subprocess-limits`
**Branch:** `test/benchmark-subprocess-limits`

**Autonomy:** L3 (unattended policy `on`, CLAUDE.md:20)

**Risk:** LOW for both issues. The batch autonomy is `guarded`.

**Merge:** `memory/pyproject.toml` is a protected path. This run opens the PR and does not merge it.

**Assumptions:**
- The fix for #83 set 300 seconds. This plan uses the same value.
- The limit change stays in the tests. The global `timeout = 120` stays, so other tests keep their short hang guard.
- For #220 the comment changes and the dependencies stay. The steward triage names this as the safe default.

**Phases 1**
1. **Phase 1: Test limits and the dependency comment**
    - **Objective:** No benchmark subprocess test has a time limit under 300 seconds. The h2 comment is true.
    - **Risk:** LOW
    - **Files-touched:** (line counts before the change)
        - `memory/tests/conftest.py` (398)
        - `memory/tests/test_slow_fixture_limits.py` (72)
        - `memory/tests/test_locomo_benchmark_run.py` (273)
        - `memory/tests/test_locomo_benchmark_hardening.py` (436)
        - `memory/tests/test_locomo_benchmark_histogram.py` (301)
        - `memory/tests/test_locomo_benchmark_metrics.py` (915, must not grow)
        - `memory/tests/test_public_qa_shards.py` (1994, must not grow)
        - `memory/pyproject.toml`
        - `CHANGELOG.md`
        - a test helper that bounds a benchmark run with a short subprocess `timeout=`, only when the inventory finds one
    - **Parallel-safe:** no, one phase only
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - Each test module that runs benchmark code in a subprocess gets 300 seconds for a test without its own marker.
        - No such module keeps a `timeout` marker under 300 seconds.
        - A hang guard of a subprocess call that bounds a benchmark run is at least 240 seconds. A timeout that a test asserts on stays.
        - A test outside these modules keeps the global limit.
        - A test fails when the module rule is removed.
        - The httpx comment says that only `tests/test_shared_client_cancel.py` needs h2. No dependency line changes.
        - CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_slow_fixture_limits.py` (cwd: `memory/`)
          EXPECT: exit 0
        - CHECK: `grep -nE 'mark\.timeout\((60|90|120|180|240)\)' memory/tests/test_*benchmark*.py memory/tests/test_public_qa_*.py memory/tests/test_merge_shards*.py` (cwd: workspace root)
          EXPECT: no output
        - CHECK: `git diff origin/develop -- memory/pyproject.toml` (cwd: workspace root)
          EXPECT: one changed line, and only its comment differs
    - **Tests to Write:** a benchmark module test without a marker gets 300 seconds. A marker of its own stays. Another module gets no new marker. No benchmark module has a marker under 300 seconds.
    - **Steps:**
        1. List each test module that runs benchmark code in a subprocess.
        2. Write the failing tests in `memory/tests/test_slow_fixture_limits.py`.
        3. Replace the two-fixture rule in `memory/tests/conftest.py` with a rule for those modules.
        4. Raise or remove the markers under 300 seconds. Raise short hang guards of benchmark subprocess calls.
        5. Change the httpx comment.
        6. Add one `CHANGELOG.md` entry under `## [Unreleased]`.

**Risks/Followups**
- A hung benchmark test now fails after 300 seconds, not after 120 seconds.

## Phase outcomes
- Phase 1: APPROVED. The inventory holds 20 modules. `memory/tests/conftest.py` names them in one set.
- Four more test files than the plan lists got longer hang guards: `test_public_benchmarks.py`, `test_public_qa_consolidation.py`, `test_public_qa_controls.py` and `test_public_qa_reuse_launcher.py`.
- A person adds each new benchmark subprocess module to the set.

## Open Issues
None.
