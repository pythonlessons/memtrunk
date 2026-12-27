## Plan: Run the subagent turn filter off the event loop

**Issue:** https://github.com/pythonlessons/memtrunk/issues/275
**Worktree:** `.claude/worktrees/turn-filter-off-loop` (relative to the repository root)
**Branch:** fix/turn-filter-off-loop

**Autonomy:** L3 (unattended policy on, CLAUDE.md:25)

The stage scrubs every turn on the event loop and then keeps only the first windows. The fix runs the filter in a worker thread and scrubs only the turns that the kept windows need. The scrub itself does not change.

**Phases (1)**

1. **Phase 1: Move the filter, take it off the loop and make the stall tests able to fail**
    - **Objective:** The turn filter does not block the event loop for a large session, and a test fails when it does.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `memory/memtrunk_memory/ingestion/subagent_turn_facts.py` (599 lines, must shrink)
        - `memory/memtrunk_memory/ingestion/subagent_turn_windows.py` (new)
        - `memory/tests/test_subagent_turn_facts.py` (1070 lines, must shrink)
        - `memory/tests/test_subagent_turn_filter.py` (new)
        - `memory/tests/test_derived_stage_scrub.py`
        - `CHANGELOG.md`
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The stage does not run the turn filter on the event loop thread. A test proves it with events, not with a clock.
        - The filter scrubs only the turns that the kept windows need. A test proves it with a count.
        - The kept windows equal the first `MAX_WINDOWS` windows of the old result.
        - Each of the six unclosed tag cases builds a window and fails under a named mutant.
        - A stall test times the filter itself.
        - The loop gaps with the repair are measured and reported.
    - **Tests to Write:** off-loop proof, bounded scrub count, window equivalence, filter CPU bound, repaired tag cases.
    - **Steps:**
        1. Move the filter and the window split to the new module with no behavior change. Move their tests to the new test file. Commit this move alone.
        2. Write the failing tests.
        3. Make the filter and the split lazy, and stop after the last kept window.
        4. Call the filter from the stage with `asyncio.to_thread`.
        5. Add the `CHANGELOG.md` entry.

**Phase 1 outcome**
- Verdict: APPROVED by a full phase review.
- The move is commit `9c6cad1`. The behavior change is the next commit.
- The stage calls the new `first_windows` with `asyncio.to_thread`.
- One MINOR finding: the window part of the six tag cases cannot show a quadratic parser. The docstring now says so.

**Final review**
- Verdict: APPROVED over the integrated diff.
- One MINOR finding: a test comment gave a mutant time that depends on the mutant form. The comment is fixed, and a reviewer checked it.

**Loop gaps (longest gap of a 10 ms heartbeat, one host)**

| Session | Direct call | Repair |
|---|---|---|
| 40 turns at the cap, prose | 0.93 s | 0.036 s |
| 40 turns at the cap, `token:` repeated | 7.23 s | 0.024 s |
| 400 turns of 65,000 characters, prose | 9.05 s | 0.077 s |
| 400 turns of 65,000 characters, `token:` repeated | 65.53 s | 0.021 s |
| 400 turns of 65,000 characters, all dropped by the tag bound | 8.40 s | 0.050 s |

**Assumptions**
- A worker thread plus bounded work is the repair. The issue names the thread as one possible repair.
- The CPU limit of the existing window tests stays as it is.

**Risks/Followups**
- One regular expression call holds the interpreter lock in a worker thread too. The phase measures the loop gaps.
- The file-size rule asks for a pure move in its own PR. This run has one PR, so the move gets its own commit.
