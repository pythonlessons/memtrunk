## Plan: Fix two benchmark test findings

The smoke comparison test gets inputs that differ. The shard launcher tests wait for their supervisors. Both changes touch tests only.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/145
**Batch:** https://github.com/pythonlessons/memtrunk/issues/164, https://github.com/pythonlessons/memtrunk/issues/145
**Worktree:** `.claude/worktrees/smoke-gate-and-supervisors`
**Branch:** `test/smoke-gate-and-supervisors`

**Autonomy:** L3 (unattended policy `on`, `CLAUDE.md:20`)

**Test gate:** targeted. **Batch risk:** LOW. **Batch autonomy:** guarded.

### Root causes

- **Issue 145.** A smoke run has no local embedder, so the gate cannot run there. `smoke_args` drops `--selection` on purpose (`benchmarks/_shared/bench_run.py:267`). The `retrieval-gate-off` fixture run therefore equals the `retrieval-gate-on` run.
- **Issue 164.** The launcher returns when each pid file exists, not when the supervisor ends. The test returns at once. Pytest can then delete the temp folder. The late supervisor fails and sleeps 60 s before each retry.

### Assumptions

- Issue 145: remove the redundant run (option b). A gate in smoke needs a stub artifact and a stub embedder, which is a large change.
- Issue 164: the fix covers each test of `test_public_qa_shards.py`, because sibling tests have the same leak.

**Phases (1)**

1. **Phase 1: Fix both test findings**
    - **Objective:** Resolve both issues with one commit for each issue.
    - **Risk:** LOW
    - **Files-touched:**
        - `memory/tests/test_longmemeval_benchmark.py` (1043 lines, must not grow)
        - `memory/tests/test_public_qa_shards.py` (2007 lines, must not grow)
        - `memory/tests/launcher_process_support.py` (new)
        - `memory/tests/test_launcher_process_support.py` (new)
        - `CHANGELOG.md`
    - **Parallel-safe:** no (one phase)
    - **Leaves system working:** YES
    - **Consumers:** `smoked` has consumers only in `test_longmemeval_benchmark.py`. `late_supervisors` has consumers only in `test_public_qa_shards.py`.
    - **Acceptance criteria:**
        - The `smoked` fixture runs `retrieval-gate-on` and `raw` only.
        - The comparison test compares inputs that differ in one abstention row. It fails when the `answerable` selector is removed from `benchmarks/_shared/bench_stats.py`.
        - A fixture waits for the processes of the test folder after each shard test. It ends the processes that stay and then fails the test.
        - The fixture matches processes only by the folder of its own test.
        - A new test proves that `end_processes` ends the process of its folder and keeps the process of another folder.
        - The two large test files do not grow. Each new file has under 500 lines.
        - CHECK: (cwd `memory/`) `MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest -p no:cacheprovider -q --basetemp "$TMPDIR/pt-lme" tests/test_longmemeval_benchmark.py` EXPECT: exit 0.
        - CHECK: (cwd `memory/`) `MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest -p no:cacheprovider -q --basetemp "$TMPDIR/pt-shards" tests/test_public_qa_shards.py tests/test_launcher_process_support.py` EXPECT: exit 0.
        - CHECK: after the previous command, `pgrep -af "$TMPDIR/pt-shards/"` EXPECT: no process line, exit 1.
        - CHECK: (cwd `memory/`) `.venv/bin/ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher tests/launcher_process_support.py tests/test_launcher_process_support.py tests/test_public_qa_shards.py tests/test_longmemeval_benchmark.py` EXPECT: exit 0.
    - **Tests to Write:**
        - `test_a_paired_comparison_has_the_answerable_scope` (rewrite)
        - a test for `end_processes` in `test_launcher_process_support.py`
    - **Steps:**
        1. Change the `smoked` fixture and the comparison test. Run the file. Commit for issue 145.
        2. Write the new test for `end_processes`. Then write the support module.
        3. Move `late_supervisors` to the support module. Apply `supervisors_end` to the module marks.
        4. Add one entry under `## [Unreleased]` in `CHANGELOG.md`. Commit for issue 164.

**Risks/Followups**
- A gate run of the retrieval runner has no end to end test (`memtrunk_benchmarks/_qa_selection.py:382`).
- The leftover count of issue 164 depends on load and on the pytest temp retention setting.
