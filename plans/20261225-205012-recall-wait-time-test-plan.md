## Plan: Recall wait time test without a runner speed limit

The test `test_the_wait_counts_against_the_maximum_time` fails on a slow runner. The maximum time of 1000 ms can end before the recall waits for a place. The test will control both clocks, so the limit ends only when the recall waits.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/243
**Worktree:** `.claude/worktrees/recall-wait-time-test`
**Branch:** test/recall-wait-time-test

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Assumptions:**
- The fix changes test code and the changelog only. Production code does not change.
- The test of the caller deadline has the same race. The issue does not name it, so this run files it as a follow-up.

**Phases 1**
1. **Phase 1: Control the clocks of the test**
    - **Objective:** The test passes at any runner speed. It fails when the wait does not count against the maximum time.
    - **Risk:** LOW
    - **Files-touched:**
        - `memory/tests/test_recall_places.py` (581 lines, it must shrink)
        - `memory/tests/test_recall_places_time.py` (new file)
        - `CHANGELOG.md`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The test stays deterministic when the work before the wait takes longer than 1000 ms.
        - The test fails when the recall takes its place outside the maximum time.
        - `memory/tests/test_recall_places.py` does not grow.
        - CHECK: `python -m pytest tests/test_recall_places.py tests/test_recall_places_time.py -p no:cacheprovider -q` in `memory/`, with `MEMTRUNK_MEMORY_EXTENSIONS=off`. EXPECT: exit 0.
        - CHECK: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher tests/test_recall_places.py tests/test_recall_places_time.py` in `memory/`. EXPECT: exit 0.
    - **Tests to Write:** `test_the_wait_counts_against_the_maximum_time` in the new file, for all six entries.
    - **Steps:**
        1. Show the failure first. Add a temporary delay over 1000 ms before the wait and run the old test.
        2. Move the test to the new file and control the clocks of the event loop and of the timing line.
        3. Run the new test with the same temporary delay. Then remove the delay.
        4. Add a temporary mutant that takes the place outside the maximum time. The test must fail. Then remove the mutant.
        5. Add the changelog entry under `## [Unreleased]`, section `### Fixed`.

**Risks/Followups**
- `test_the_wait_counts_against_the_deadline_of_the_caller` in `memory/tests/test_recall_places.py` has the same 1000 ms race.
