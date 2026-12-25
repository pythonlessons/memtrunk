## Plan: Keep a claim with its owner and skip held digests

The plan fixes two LOW bugs of issue 203. `release` and `fail` will change a job only when the caller still holds the claim. Digests that a closed switch holds back will take no place in the mining batch.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/203
**Worktree:** `.claude/worktrees/claim-owner-held-digests`
**Branch:** fix/claim-owner-held-digests

**Autonomy:** L3 (unattended policy `on`, CLAUDE.md:20)

**Phases**
1. **Phase 1: Claim owner check and mining batch fill**
    - **Objective:** Close both findings of the issue.
    - **Risk:** MEDIUM. The change touches job claims and the data of users who switched memory off.
    - **Files-touched:**
      - `memory/memtrunk_memory/repositories/consolidation_jobs.py` (799 lines, must not grow)
      - `memory/memtrunk_memory/ingestion/consolidation.py` (2822 lines, must not grow)
      - `memory/memtrunk_memory/ingestion/mining_spend.py` (118 lines)
      - `memory/memtrunk_memory/repositories/session_memory.py` (3257 lines, must not grow)
      - `memory/tests/test_claim_owner.py` (new)
      - `memory/tests/test_held_digest_mining.py` (new)
      - `memory/tests/test_dead_revive.py`
      - `memory/tests/test_consolidation_statement_timeout_pg.py`
      - `memory/tests/test_digest_queue_pg.py`
      - `CHANGELOG.md`
    - **Parallel-safe:** yes (single phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - `release` and `fail` change a job only when the claim still matches `claimedBy` and `claimedAt`.
      - A test holds a worker after the commit of its digest. Another worker claims the job. The test cancels the first worker. The claim of the second worker does not change.
      - The same result holds for a second claim of the same process tag, and for the `fail` path.
      - Held digests (memory off, or Deep memory off) take no place in the batch of another user.
      - A test with more held digests than the batch size finds the digest of another user mined.
      - Held digests stay unmarked. They are mined after the switch opens.
      - CHECK: `cd memory && MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_claim_owner.py`
        EXPECT: exit 0.
      - CHECK: `cd memory && MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_held_digest_mining.py`
        EXPECT: exit 0.
      - CHECK: `git diff --numstat origin/develop -- memory/memtrunk_memory/repositories/consolidation_jobs.py memory/memtrunk_memory/ingestion/consolidation.py memory/memtrunk_memory/repositories/session_memory.py`
        EXPECT: for each file, added lines are not more than removed lines.
    - **Tests to Write:**
      - Cancel after the digest commit keeps the claim of a second worker.
      - Cancel after the digest commit keeps a later claim with the same process tag.
      - Error after the digest commit keeps the claim of a second worker.
      - More Deep-off digests than the batch size do not hold back another user.
      - More memory-off digests than the batch size do not hold back another user.
      - Held digests are mined after the switch opens.
    - **Steps:**
      1. Write the failing tests.
      2. Return `claimedAt` and `claimedBy` from the claim statements.
      3. Pass the claimed job to `release` and `fail`, and match both columns.
      4. Page the read of old digests with a `(ts, id)` cursor until the batch is full or the read is empty.
      5. Move the switch filter into that loop. Keep the rule that a failed switch lookup mines nothing.
      6. Add the CHANGELOG entry under `## [Unreleased]`.

**Risks/Followups**
- `complete` matches a job by id only. A replaced worker can mark the job of the new owner `done`. `memory/memtrunk_memory/repositories/consolidation_jobs.py:345`
- A stale heartbeat can make a new claim look alive. `memory/memtrunk_memory/repositories/consolidation_jobs.py:523`
- The stale-claim reaper selects ids and then updates them. A new claim between the two steps can be freed. `memory/memtrunk_memory/repositories/consolidation_jobs.py:673`
- A large backlog of held digests costs one query for each page in each tick.
- Open draft pull requests also change the consolidation files. The sync step resolves conflicts.
