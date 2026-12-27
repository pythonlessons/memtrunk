## Plan: Stop enrichment for users with memory off

The enrichment worker will leave out the rows of a user whose memory is off. The selection queries filter those rows. A send scope reads the switch again before each embedder request.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/287
**Worktree:** `.claude/worktrees/enrichment-memory-off`
**Branch:** `fix/enrichment-memory-off`

**Autonomy:** L3 (unattended policy `on`, `CLAUDE.md:25`)

**Declarations read at startup**
- Merge policy `auto` (`CLAUDE.md:23`). Unattended policy `on` (`CLAUDE.md:25`). Test gate `targeted` (`CLAUDE.md:28`). Changelog `file` (`CLAUDE.md:30`). Review gate: no line, so off.
- Issue labels: `risk:MEDIUM`, `autonomy:guarded`.

**Assumptions**
- "Memory off" means the hard terms only: org off, org inactive, user disabled, admin off and self off. The other background jobs use the same terms.
- A Deep memory forbid does not count. So the predicate is `hard_off_exists`, not `hard_off_user_ids`.
- With auth off, enrichment behaves as it does today, if the other jobs do the same.
- The turns of an off user stay in the inbox. The worker enriches them when memory is on again. The retention sweep still deletes them by age.

**Phases**
1. **Phase 1: Filter the selections and gate the sends**
    - **Objective:** No enrichment path sends the stored text of a user whose memory is off.
    - **Risk:** MEDIUM. The change only narrows what the service sends. It adds no migration and no public contract. A fault can delay enrichment, and a later tick can recover it.
    - **Files-touched** (line count before the change):
        - `memory/memtrunk_memory/repositories/enrichment_backlog.py` (380)
        - `memory/memtrunk_memory/repositories/session_memory.py` (3269, must not grow)
        - `memory/memtrunk_memory/ingestion/enrichment.py` (1570, must not grow)
        - `memory/memtrunk_memory/ingestion/job_send_scope.py` (109)
        - `memory/memtrunk_memory/ingestion/backlog_cursor.py` (233)
        - `memory/tests/test_model_send_census.py` (453)
        - `memory/tests/model_send_census_support.py` (231)
        - `memory/tests/test_enrichment_memory_off.py` (new)
        - `memory/README.md` (the section "Memory off during a job")
        - `CHANGELOG.md` (entry under `## [Unreleased]`)
    - **Parallel-safe:** no (one phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. Each of the four selections (live lane, backlog, stale embedding, stale chunk) leaves out the rows of an off user.
        2. A batch smaller than the rows of the off user still fills with the rows of other users.
        3. A user with only a Deep memory forbid is still enriched.
        4. A switch that goes off between the selection and a send stops that send. The refusal charges no retry and no quarantine.
        5. A failed state read sends nothing.
        6. An org that goes off and on again loses no turn, also with the backlog cursor on.
        7. The census table holds no `gap` entry for `enrichment.py`, and each new entry states a true claim.
        8. `enrichment.py` and `session_memory.py` do not grow in lines.
            CHECK: `git diff --numstat origin/develop -- memory/memtrunk_memory/ingestion/enrichment.py memory/memtrunk_memory/repositories/session_memory.py` (repository root)
            EXPECT: for each file, the added count is not above the deleted count.
        9. The new and the existing targeted tests pass.
            CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_enrichment_memory_off.py tests/test_model_send_census.py` (in `memory/`)
            EXPECT: exit status 0.
        10. The lint gates pass.
            CHECK: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher && python -m mypy memtrunk_memory ../memtrunk_launcher` (in `memory/`)
            EXPECT: exit status 0.
    - **Tests to Write:** one test for each of criteria 1 to 6, with a red control for each guard.
    - **Testing approach:** test-first.
    - **Steps:**
        1. Write the failing tests.
        2. Add the predicate to the selections.
        3. Add the send scope and open it around each send.
        4. Add the org versions to the backlog cursor rules.
        5. Update the census table, the README and the changelog.
        6. Run the targeted tests, the red controls and the lint gates.

**Phase 1 outcome**
- Verdict: APPROVED by the phase review.
- The work also changed `memory/memtrunk_memory/repositories/stats.py` and `memory/memtrunk_memory/ingestion/enrichment_backlog_cache.py`. The backlog counts now agree with the selections.
- `quarantined` and `maxAttempts` in `embed_backlog` counted the rows of off users after the phase review. Commit `b0a2084` fixed that.
- The final whole-task review: APPROVED.

**Risks/Followups**
- A delete of the principal row of an off user releases the waiting turns (`memory/memtrunk_memory/repositories/principals.py:171`).
- The direct remember path embeds text without a memory-off read (`memory/memtrunk_memory/ingestion/direct_ingest.py:296`).
- A refused send logs a "batched embed failed" warning (`memory/memtrunk_memory/clients/embedder_client.py:405`).
