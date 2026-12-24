## Plan: Raise the time limit for the slow benchmark fixtures

The module fixtures `smoked` and `launched` run full benchmark smoke runs. A hook in `memory/tests/conftest.py` gives the tests that use them a 300 second limit. All other tests keep their limit.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/83
**Worktree:** `.claude/worktrees/benchmark-fixture-time-limit`
**Branch:** test/benchmark-fixture-time-limit

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Cause**
- `smoked` runs `run.sh --smoke` three times, one after the other (`memory/tests/test_longmemeval_benchmark.py:90`).
- The pytest-timeout limit of one test item includes the setup of a module fixture. So the first test that uses the fixture pays all of it.
- A fixture failure is cached. So one timeout fails every test that uses the fixture in that worker.
- The cost is real work, mostly interpreter imports and benchmark stages. The research found no large fixed wait to remove.
- `launched` in `memory/tests/test_merge_shards_partial.py` has the same shape and the same 120 second limit. In the research run, its setup took longer than the setup of `smoked`.

**Assumptions**
- The steward triage allows a cheaper fixture or a higher limit. This plan takes the higher limit.
- The scope includes `launched`, because it is a module fixture of the memory benchmark tests with the same fault.

**Phases (1 phase)**
1. **Phase 1: Set a 300 second limit for the two slow fixtures**
    - **Objective:** A loaded machine no longer fails these tests at 120 seconds.
    - **Risk:** LOW
    - **Files-touched:**
        - `memory/tests/conftest.py` (380 lines now)
        - `memory/tests/test_slow_fixture_limits.py` (new)
        - `CHANGELOG.md`
    - **Parallel-safe:** yes (only phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - Every test that uses `smoked` or `launched` in its own module has a 300 second limit.
        - No other test changes its limit. A test with its own `timeout` marker keeps it.
        - If a listed module or fixture is renamed or removed, a test fails.
        - `memory/pyproject.toml` and `memory/tests/test_longmemeval_benchmark.py` do not change.
        - CHECK: in `memory/`, `MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest tests/test_slow_fixture_limits.py -p no:cacheprovider -q`
        - EXPECT: exit status 0.
        - CHECK: in `memory/`, `.venv/bin/ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher tests/conftest.py tests/test_slow_fixture_limits.py`
        - EXPECT: exit status 0.
    - **Tests to Write:** the hook marks a matching item. The hook skips another module, another fixture and a marked item. Each listed module defines its listed fixture.
    - **Steps:**
        1. Write the tests and see them fail.
        2. Add the hook and the module-to-fixture table to `conftest.py`.
        3. Add the `CHANGELOG.md` entry under `## [Unreleased]`.

**Risks/Followups**
- A real hang in these tests now takes 300 seconds to fail.
- The gate-on and gate-off smoke runs compute the same result, because the smoke path drops the selection option (`benchmarks/_shared/bench_run.py`).
- Other subprocess tests keep their limits. A heavy load can still make one of them pass its limit.

## Phase outcomes
- Phase 1: the reviewer returned APPROVED. Files: `memory/tests/conftest.py`, `memory/tests/test_slow_fixture_limits.py`, `CHANGELOG.md`. No open issues.
- Final review, cycle 1: NEEDS_REVISION for the changelog text and sentences in this plan. A small fix follows.
