## Plan: Complete a job only under its claim

`complete` matches a job by id only. A worker that lost its claim can change the job of a second worker and store a second digest. The fix makes `complete` check the claim, and the store transaction rolls back when the claim is lost.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/225
**Worktree:** .claude/worktrees/complete-lost-claim
**Branch:** fix/complete-lost-claim

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Refined spec**

- Objective: only the worker that holds a claim can complete its job and keep its digest.
- In scope: `complete`, its two callers, the lost-claim handling, tests and the changelog entry.
- Out of scope: a claim counter column, a migration, `release_claimed_by` and CI files.
- Success: the three acceptance criteria of the issue hold.

**Assumptions**

- A claim is lost when the row no longer matches `_own_claim`. A released or reclaimed job counts, also with no second claimer yet.
- A lost claim is not a failure of the session. The worker writes nothing to the job.
- The paid call stays charged.

**Phases**

1. **Phase 1: Claim check in `complete`**
    - **Objective:** `complete` changes a job only under the caller's claim, and a lost claim rolls back the store transaction.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `memory/memtrunk_memory/repositories/consolidation_jobs.py` (752 lines, must not grow)
        - `memory/memtrunk_memory/repositories/consolidation_progress.py` (117 lines)
        - `memory/memtrunk_memory/ingestion/consolidation.py` (2899 lines, must not grow)
        - `memory/tests/test_claim_lease_races.py` (392 lines)
        - `memory/tests/test_claim_owner.py` (113 lines, docstring)
        - `memory/tests/test_consolidation_statement_timeout_pg.py` (654 lines, must not grow)
        - `memory/tests/test_digest_queue_pg.py` (200 lines)
        - `memory/tests/test_digest_content_scrub.py` (168 lines)
        - `memory/tests/test_entity_orphan_cleanup.py` (404 lines)
        - `memory/tests/test_memory_fact_quality.py` (235 lines)
        - `CHANGELOG.md`
    - **Parallel-safe:** no, it is the only phase
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - `complete` changes a job only when the caller still holds its claim, with and without a `session`.
        - With a lost claim, the digest transaction rolls back. It stores no digest, no entities and no turn stamps.
        - With a lost claim, the first worker leaves the job row of the second worker unchanged.
        - A PostgreSQL test lets a second worker claim the job before the first one stores its digest. CI runs it.
        - CHECK: `git diff --numstat origin/develop -- memory/memtrunk_memory/repositories/consolidation_jobs.py memory/memtrunk_memory/ingestion/consolidation.py` in the workspace. EXPECT: added lines are not more than deleted lines in each file.
    - **Tests to Write:** a two-worker scenario in `PG_SCENARIOS`, also run on SQLite. A case for `complete` without a `session` under a lost claim.
    - **Steps:**
        1. Write the two-worker test and see it fail.
        2. Add the `ClaimLost` exception and pass the claimed job to `complete`.
        3. Handle `ClaimLost` beside `SourceErasedError` in the worker.
        4. Update the test callers and the stale comments.
        5. Add the changelog entry.
        6. Run the targeted tests, the red control and the lint gates.

**Phase outcome**
- Phase 1: the phase review and the final review approved.
- Two review rounds found no fault above MINOR. A small fix commit closed the MINOR findings in touched or stale text.
- Added to `Files-touched`: `memory/memtrunk_memory/ingestion/item_progress.py` (a stale comment) and the new `memory/tests/claim_support.py`.
- `CHANGELOG.md` holds the entry under `Fixed`, as `Changelog: file` asks.

**Risks/Followups**
- `release_claimed_by` matches a process tag, not one claim. It can free a claim whose digest still runs. After this fix, that digest rolls back and the job runs again (`memory/memtrunk_memory/repositories/consolidation_jobs.py:645`). The review checks how likely this is.
