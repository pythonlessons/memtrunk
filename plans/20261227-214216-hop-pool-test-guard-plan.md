## Plan: Guard the pool project of a hop

**Issue:** https://github.com/pythonlessons/memtrunk/issues/255
**Worktree:** .claude/worktrees/hop-pool-project-guard
**Branch:** test/hop-pool-project-guard

**Autonomy:** L3 (unattended policy on, CLAUDE.md:25)

This plan changes test code only. It makes one test fail when `run_hop` drops the project of the pool. It also gives the flush loop test one connection for each session.

**Assumptions**
- The issue is a group issue. The body finding and the comment box of the issue author both count.
- The comment box is LOW, so this run does it and files nothing for it.

**Phases (1)**
1. **Phase 1: Repair the two tests**
    - **Objective:** Both tests guard what their names claim.
    - **Risk:** LOW
    - **Files-touched:**
        - `memory/tests/test_switch_and_own_rows.py` (427 lines)
        - `memory/tests/test_recall_totals_persistence.py` (412 lines)
        - `CHANGELOG.md` (entry under `## [Unreleased]`)
    - **Parallel-safe:** no (single phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - `test_a_hop_over_a_pool_records_the_project_of_the_pool` fails when `run_hop` records only `row_projects(shown)`.
        - The same test passes on the unchanged production code.
        - `test_the_loop_flushes_on_its_interval_and_stop_writes_the_rest` uses one connection for each session.
        - A test forces a read session to open and close between the flush write and its commit, and it passes.
        - The forced order fails when the test uses the shared connection of `db_engine` (red control).
        - No production file changes.
    - **Tests to Write:** the changed hop test and the forced order of the flush loop test.
    - **Steps:**
        1. Change the hop test so that the hop shows no row of the project of the pool.
        2. Move the flush loop test to `install_engine` and add the forced order.
        3. Run the red controls on temporary copies of the code, then remove them.
        4. Add the changelog entry. Run the targeted tests and the lint gates.

**Phase outcomes**
- Phase 1: APPROVED by the phase review. The changed files are the two test files and `CHANGELOG.md`.
- The review found one MINOR gap. A read error in the first flush did not fail the test. A follow-up edit counts the hook calls.
- The final review found that the loop could write the rest before `stop_flush`. A follow-up edit waits until the loop starts its long wait.
