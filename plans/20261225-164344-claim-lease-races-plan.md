## Plan: Fix two claim races of the consolidation queue

A worker that lost its claim can still write a heartbeat. The stale claim reaper can free a claim that another worker made after its read. This plan makes both writes depend on the claim.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/228
**Batch:** https://github.com/pythonlessons/memtrunk/issues/228, https://github.com/pythonlessons/memtrunk/issues/229
**Worktree:** `.claude/worktrees/claim-lease-races`
**Branch:** `fix/claim-lease-races`

**Autonomy:** L3 (unattended policy `on`, CLAUDE.md:20)

**Assumptions:**
- A claim is the job `id` with status `claimed`, `claimedBy` and `claimedAt`. Pull request 222 uses the same identity and is still open.
- The fix needs no migration.

**Phases 1**
1. **Phase 1: Guard the heartbeat write and the reaper update**
    - **Objective:** Both writes change a row only for the claim that they belong to.
    - **Risk:** MEDIUM
    - **Files-touched:** (line counts before the change)
        - `memory/memtrunk_memory/repositories/consolidation_jobs.py` (799, must shrink)
        - `memory/memtrunk_memory/repositories/consolidation_progress.py` (new)
        - `memory/memtrunk_memory/ingestion/item_progress.py`
        - `memory/memtrunk_memory/ingestion/consolidation.py` (2822, must not grow)
        - `memory/tests/test_claim_lease_races.py` (new)
        - one PostgreSQL test file that `.github/workflows/ci.yml` already lists, when it stays at 500 lines or fewer
        - `CHANGELOG.md`
    - **Parallel-safe:** no, one phase only
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - A heartbeat changes the progress row only when the caller still holds its claim.
        - A test lets a second worker claim the job. A write of the first worker leaves the second heartbeat unchanged.
        - The reaper frees a job only when its claim is still stale at the update.
        - A test makes a new claim between the read and the update. The new claim and its progress row stay unchanged.
        - A live claim still writes its heartbeat.
        - The new SQL runs on SQLite and on PostgreSQL.
        - Each new guard has a negative control. A test fails when the guard is removed.
        - CHECK: `wc -l < memory/memtrunk_memory/repositories/consolidation_jobs.py` (cwd: workspace root)
          EXPECT: less than 799
        - CHECK: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` (cwd: `memory/`)
          EXPECT: exit 0
        - CHECK: `python -m mypy memtrunk_memory ../memtrunk_launcher` (cwd: `memory/`)
          EXPECT: exit 0
        - CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_claim_lease_races.py` (cwd: `memory/`)
          EXPECT: exit 0
    - **Tests to Write:** late heartbeat of an old claim, live heartbeat, reaper against a new claim, reaper against a truly stale claim.
    - **Steps:**
        1. Move `upsert_progress` and its column list to `consolidation_progress.py` as a pure move. Re-export the name. Commit this move alone.
        2. Write the failing tests.
        3. Return `claimedAt` and `claimedBy` from `claim_batch`, with the same text as pull request 222.
        4. Make `upsert_progress` take the claimed job and write only for that claim. Pass the job through `_ItemProgress`.
        5. Add the stale predicate to the reaper update.
        6. Add the changelog entry at the end of the `Fixed` section.

**Risks/Followups**
- Pull request 222 is open and edits the same files. The sibling that merges second resolves the conflict.
- `complete` matches a job by `id` only, so a replaced worker can finish a new claim (`memory/memtrunk_memory/repositories/consolidation_jobs.py:345`).
- `release_claimed_by` deletes progress rows with no claim check (`memory/memtrunk_memory/repositories/consolidation_jobs.py:712`).

## Phase outcome
- Phase 1: the phase review was APPROVED with three MINOR findings. A revision fixed them in commit `7586dfb`.
- The revision added `FOR UPDATE SKIP LOCKED` to the reaper read and `SKIP LOCKED` to its progress delete.
- Pull request 222 merged during the run. The branch holds a merge of `origin/develop`, and `_own_claim` has one definition.
- The final review of the integrated diff was APPROVED.
- The test selection did not cover the new module, so the full suite ran. It passed.

## Open Issues
None.
