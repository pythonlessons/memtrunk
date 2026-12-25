## Plan: Make the caller deadline test of a waiting recall independent of the runner

The test uses a caller deadline of 1000 ms with real clocks. On a slow runner the deadline can end before the recall waits for a place. The test will control its clocks. Production code does not change.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/247
**Worktree:** .claude/worktrees/recall-caller-deadline-test
**Branch:** test/recall-caller-deadline-test

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Related work**

- PR 246 fixes the sibling test of issue 243. It is open and its CI fails on the hygiene guard.
- PR 246 adds `memory/tests/test_recall_places_time.py`. This task uses its own file name, so the two branches add no file with the same name.
- Both branches delete adjacent tests in `memory/tests/test_recall_places.py` and add one changelog entry. A later sync can need a mechanical merge.

**Phases 1**

1. **Phase 1: Control the clocks of the caller deadline test**
    - **Objective:** The test fails when the wait does not count against the deadline of the caller. Its result does not depend on the speed of the runner.
    - **Risk:** LOW
    - **Files-touched:**
      - `memory/tests/test_recall_places.py` (581 lines, it only shrinks)
      - `memory/tests/test_recall_places_deadline.py` (new)
      - `CHANGELOG.md`
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The new test passes. CHECK: in `memory/`, `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_recall_places_deadline.py tests/test_recall_places.py tests/test_public_surface_hygiene.py` EXPECT: exit 0.
        - With a temporary mutant that does not count the wait against the caller deadline, the new test fails.
        - With a temporary delay before the wait that is longer than 1000 ms, the old test fails and the new test passes.
        - `memory/tests/test_recall_places.py` has fewer lines than before.
        - `git status` shows no change under `memory/memtrunk_memory/`.
    - **Tests to Write:** `test_the_wait_counts_against_the_deadline_of_the_caller` (moved and rewritten)
    - **Steps:**
        1. Trace how the caller deadline is measured.
        2. Move the test to the new file and control the clocks.
        3. Run the mutant and the delay checks, then restore the source.
        4. Add one entry under `## [Unreleased]` in `CHANGELOG.md`.

**Risks/Followups**

- The other tests in `memory/tests/test_recall_places.py` can use real time limits too. This task does not change them.

## Phase outcome

- Phase 1: APPROVED. The full review was also the final review of the task.
- Files: the two test files and `CHANGELOG.md`.
- Open issues: none. Two follow-ups are issues 249 and 250.
