## Plan: End-to-end retrieval run with the gate on

Add one test that runs the retrieval runner through `run.sh` with the recall gate on. The test uses a stub gate artifact and a stub embedder inside the subprocess. It shows a row that the gate changes. No production code changes.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/224
**Worktree:** .claude/worktrees/gate-on-retrieval-run
**Branch:** test/gate-on-retrieval-run

**Autonomy:** L3 (unattended policy on, CLAUDE.md:25)

**Assumptions**
- "The retrieval runner" is `memtrunk_benchmarks/_retrieval_run.py`, which `benchmarks/<name>/run.sh` starts through `benchmarks/_shared/bench_run.py`.
- A smoke run drops the gate options on purpose (`benchmarks/_shared/bench_run.py:267`). The test does not change that behavior.

**Phases**
1. **Phase 1: Gate-on retrieval run test**
    - **Objective:** A test runs the retrieval runner end to end with the gate applied and shows a row that the gate changes.
    - **Risk:** LOW
    - **Files-touched:**
      `memory/tests/test_benchmark_gate_run.py` (new, at most 500 lines)
      `memory/tests/conftest.py` (add the module to `BENCHMARK_SUBPROCESS_MODULES`)
      `CHANGELOG.md` (one entry under `## [Unreleased]`)
    - **Parallel-safe:** yes (one phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - The test starts `benchmarks/<name>/run.sh` as a subprocess. The gate is on and the run is not a smoke run.
      - The test shows that at least one result row differs because of the gate. The comparison run differs only in the gate.
      - The test fails when the gate keeps every candidate row (red control).
      - The test uses no network, no model download and no LLM.
      - The test runs in CI and does not skip there.
      - CHECK: in `memory/`, `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest tests/test_benchmark_gate_run.py -q -p no:cacheprovider` EXPECT: exit 0, no skip
    - **Tests to Write:** `test_the_gate_changes_a_row_of_a_retrieval_run`
    - **Steps:**
        1. Read the preflight, the probe and the gate path of the runner.
        2. Write the stub artifact and the stub embedder, and inject them into the subprocess.
        3. Write the test with a small dataset fixture.
        4. Run the red control. Then run lint.

**Risks/Followups**
- If the test needs a change of production code, the run stops and asks the owner.
