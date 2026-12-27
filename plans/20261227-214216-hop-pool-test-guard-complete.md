## Plan Complete: Guard the pool project of a hop

Two memory tests now guard what their names claim. No production code changed.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/255
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/298

**Phases Completed:** 1 of 1
1. Phase 1: Repair the two tests

**All Files Created/Modified:**
- `memory/tests/test_switch_and_own_rows.py`
- `memory/tests/test_recall_totals_persistence.py`
- `CHANGELOG.md`
- `plans/20261227-214216-hop-pool-test-guard-plan.md`
- `plans/20261227-214216-hop-pool-test-guard-complete.md`

**Findings of the group issue**
- Body finding, the hop over a pool: done. The hop now shows no row of the project of the pool.
- Comment box, the recall totals loop: done. Each session has its own connection, and a forced read passes.

**Reviews**
- The phase review returned APPROVED. It found that a failed read in the first flush did not fail the loop test. A later commit fixed it.
- The first final review returned APPROVED. It found that the loop could write the last recalls before `stop_flush`. A later commit fixed it.
- The final re-review returned APPROVED.

**Test Coverage:**
- Tests changed: the hop test and the loop test.
- `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -n 2 -p no:cacheprovider -q tests/test_recall_totals_persistence.py tests/test_switch_and_own_rows.py` (in `memory/`): 106 passed, exit 0.
- `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` and the two test files (in `memory/`): exit 0.
- `python -m mypy memtrunk_memory ../memtrunk_launcher` (in `memory/`): exit 0.
- `python -m pytest -q tests/test_public_surface_hygiene.py` (in `embedder/`): 31 passed, exit 0.
- Red controls: each one failed the changed test as expected.
    - `run_hop` with only `row_projects(shown)`.
    - The loop test on the shared connection of `db_engine`.
    - A one-time failed read in the flush hook.
    - `stop_flush` without its final write, with the loop awake first.
- Left to CI: the full `memory/` and `embedder/` suites.

Test gate: targeted (2 tests), full suite left to the MR pipeline
- `memory/tests/test_recall_totals_persistence.py`
- `memory/tests/test_switch_and_own_rows.py`
- Reason: the project declares `Test gate: targeted`, and both changed test files select themselves.

Revision cycles: 0

Reflection rows written: 0

**Merge**
- The issue is `risk:LOW` and `autonomy:agent-ok`, and the phase risk is LOW.
- The protected-path check exited with 0.
- The CI result and the merge go into a comment on the pull request.

**On this machine**
- The task worktree stays until the merge. The sweep removes it after the merge.

**Lessons and skills**
- No candidate.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A failed flush read did not fail the loop test | debt | LOW | agent-ok | `memory/tests/test_recall_totals_persistence.py:337` | `memory/tests/test_recall_totals_persistence.py` | fixed in this run |
| The loop could write the last recalls before the stop | debt | LOW | agent-ok | `memory/tests/test_recall_totals_persistence.py:353` | `memory/tests/test_recall_totals_persistence.py` | fixed in this run |
| A dead loop hides the earlier assert error of the loop test | debt | LOW | agent-ok | `memory/tests/test_recall_totals_persistence.py:363` | `memory/tests/test_recall_totals_persistence.py` | not filed: low risk |
