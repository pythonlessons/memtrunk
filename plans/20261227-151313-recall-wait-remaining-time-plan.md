## Plan: Check the time left after a recall place wait

**Issue:** https://github.com/pythonlessons/memtrunk/issues/250
**Worktree:** `.claude/worktrees/recall-wait-remaining-time` (repository-relative)
**Branch:** test/recall-wait-remaining-time

**Autonomy:** L3 (unattended policy on, CLAUDE.md `Unattended policy:` line)

Add one test case. A recall with a caller deadline waits for a place, gets it, and then searches. The case fails when that search gets the full caller deadline again. No production code changes.

**Coverage check (the issue asks for it first)**

- One caller timer covers the place wait and the search (`memory/memtrunk_memory/shared/recall_limits.py`, `within_recall_time`).
- The existing case in `memory/tests/test_recall_places_deadline.py` never frees the place. So no code after the wait runs in it.
- The maximum time case in `memory/tests/test_recall_places_time.py` ends on the maximum time, not on the caller time.
- The red control of phase 1 shows by a run whether any existing case sees the fault.

**Assumptions**

- The gap is in the tests only. The production code is correct today.
- The changelog gets one contributor line, as the earlier test changes did (`Changelog: file`).

**Phases 1**

1. **Phase 1: Add the case for a search after a place wait**
    - **Objective:** A test fails when a search after a place wait gets the full caller deadline again.
    - **Risk:** LOW
    - **Files-touched:**
      `memory/tests/test_recall_places_deadline.py` (61 lines)
      `CHANGELOG.md`
    - **Parallel-safe:** no, it is the only phase
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The new case holds the only place, starts a recall with a caller deadline, lets a part of the deadline pass, frees the place, and waits until the search starts. It then moves the clock past the original deadline, but not past a second full deadline. It requires the shed result and a stopped search.
        - The case uses events and the loop clock. It uses no fixed sleep. It takes under 1 second.
        - CHECK (cwd `memory/`): `MEMTRUNK_MEMORY_EXTENSIONS=off <worktree python> -m pytest tests/test_recall_places_deadline.py -p no:cacheprovider -q`. EXPECT: exit 0.
        - CHECK (red control, on a copy of `memory/` under `$TMPDIR`): a mutant restarts the full caller deadline after the place wait. Run the same command. EXPECT: the new case fails on an assertion, not on a hang of the test run.
        - `CHANGELOG.md` has one new contributor line under `## [Unreleased]`.
    - **Tests to Write:** one case in `memory/tests/test_recall_places_deadline.py`
    - **Testing approach:** implementation-first, then the red control.

**Phase 1 outcome**

- Verdict: APPROVED. The final review is also APPROVED.
- Files: the deadline test file and `CHANGELOG.md`.
- The review asked for a smaller clock step during the wait. That fix is in.
- Open issues: none.
