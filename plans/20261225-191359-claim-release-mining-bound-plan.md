## Plan: Claim release, heartbeat wording and bounded digest read

The plan fixes three findings in the consolidation worker. One implementation phase holds all three, because each change is small and they share one area.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/235
**Batch:** https://github.com/pythonlessons/memtrunk/issues/234, https://github.com/pythonlessons/memtrunk/issues/226, https://github.com/pythonlessons/memtrunk/issues/235
**Worktree:** `.claude/worktrees/claim-release-mining-bound`
**Branch:** fix/claim-release-mining-bound

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Batch risk:** MEDIUM. **Batch autonomy:** guarded.

**Assumptions**
- #235: a docstring change meets the acceptance criterion. No retry logic is added.
- #226: the page bound and the resume position apply only in a process that runs the periodic worker. A process that runs one tick keeps no position, so it reads as before. With a bound there, held digests would hold back the others for ever.
- #226: the bound is a constant. No new setting is added.

**Phases 1**
1. **Phase 1: Claim release, heartbeat wording and bounded digest read**
    - **Objective:** Meet the acceptance criteria of #234, #226 and #235.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - memory/memtrunk_memory/repositories/consolidation_jobs.py (747 lines, must not grow)
        - memory/memtrunk_memory/repositories/consolidation_progress.py (91 lines)
        - memory/memtrunk_memory/ingestion/consolidation.py (2803 lines, must not grow)
        - memory/memtrunk_memory/ingestion/mining_spend.py (142 lines)
        - memory/tests/test_claim_lease_races.py (339 lines)
        - memory/tests/test_held_digest_mining.py (139 lines)
        - memory/README.md (only if it describes the changed behavior)
        - CHANGELOG.md
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - #234: the release of own claims keeps the progress row of a job that is claimed again. A test makes a new claim between the read and the delete and finds its progress row unchanged.
        - #235: the docstring of `effective_heartbeat_cutoff_sec` states that a write can be skipped. It no longer promises one write in each interval.
        - #226: one tick of the periodic worker reads at most a fixed number of pages of old digests.
        - #226: held digests do not hold back the digests of other users, also when the bound ends a tick.
        - #226: a test with more held digests than one tick may read finds the digest of another user mined after a bounded number of ticks.
        - CHECK: in `memory/`, `MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_claim_lease_races.py tests/test_held_digest_mining.py tests/test_mining_spend.py`. EXPECT: exit 0.
        - CHECK: in `memory/`, `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` and `python -m mypy memtrunk_memory ../memtrunk_launcher`. EXPECT: exit 0.
    - **Steps:**
        1. Write the failing tests for #234 and #226.
        2. Share the progress delete of the reaper with the release of own claims.
        3. Bound the digest read and keep the resume position.
        4. Correct the heartbeat docstrings.
        5. Add the changelog entries.

**Risks/Followups**
- The release of own claims updates the job row before the progress row. An erase locks them in the other order.

**Phase 1 outcome:** APPROVED. Two MINOR findings. The text gap is fixed. The rare stall of a full batch that stays unused goes to a follow-up issue.
