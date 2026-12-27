## Plan: Loose turn place and retention skip

Place a turn with no project by the captured turns too, so a digest sends no text to the wrong project. Make the retention skip rule read a client text as the digest does. Give the entity graph a stable order.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/213
**Batch:** https://github.com/pythonlessons/memtrunk/issues/216, https://github.com/pythonlessons/memtrunk/issues/213
**Worktree:** `.claude/worktrees/loose-turn-and-retention-skip`
**Branch:** fix/loose-turn-and-retention-skip

**Autonomy:** L3 (unattended policy `on`, `CLAUDE.md` line `Unattended policy:`)

**Test gate:** targeted. CI runs the full suite on the pushed head.

**Merge decision:** open the pull request and never merge it. Phase 2 has risk HIGH.
- Phase 2 decides which captured text goes to a model provider.
- It adds a write before the capture retention sweep deletes text.
- It moves code that the erase uses.
- The label of issue 216 changed from `autonomy:agent-ok` to `autonomy:guarded` for this batch.

**First read of the issues:** 2026-12-26T21:47Z. Comment ids:
- 213: 8063834725, 8103783784.
- 216: 8065125274, 8073431892, 8073504184, 8103784179.

**Boxes of the group issue 216:**
- Body: both acceptance criteria (Phase 1).
- Comment 8073431892, author is the issue author: "entity_subgraph limits relations without an order" (Phase 1).

**Assumptions:**
- The order of turns with the same timestamp stays the order that the erase uses.
- Captured turns that the sweep deleted before this change stay lost. The change cannot recover them.

**Phases (2)**
1. **Phase 1: Retention skip rule and relation order** (issue 216)
    - **Objective:** Enrichment makes no new row for a client text that the sweep deletes again. Two equal graph reads return the same relations.
    - **Risk:** MEDIUM
    - **Files-touched:**
      `memory/memtrunk_memory/repositories/retention_skip.py` (230 lines)
      `memory/memtrunk_memory/repositories/stats.py` (544 lines, must not grow)
      `memory/tests/test_enrichment_retention_skip.py` (398 lines)
      `memory/tests/test_entity_subgraph.py`
      `memory/tests/test_session_memory_reader_census.py` (839 lines, must not grow)
    - **Parallel-safe:** no. Phase 2 also edits the census test.
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - Enrichment makes no new row for a client text that starts with an injected block or a no-break space, when the retention sweep would delete the row again.
      - A test runs several cycles with a short memory retention and a long capture retention.
      - The text of a person still gets its row.
      - Two equal calls of `entity_subgraph` return the same relations when an entity has more relations than the limit.
    - **Tests to Write:** several cycles with client texts, parity of the skip rule with the digest, a stable order of the graph read.
2. **Phase 2: Place loose turns by captured turns** (issue 213)
    - **Objective:** The digest run, the parked expiry and the waiting count place a loose turn by the captured turns with no memory row too.
    - **Risk:** HIGH
    - **Files-touched:**
      `memory/memtrunk_memory/repositories/turn_history.py` (new)
      `memory/memtrunk_memory/repositories/unread_turns.py` (224 lines)
      `memory/memtrunk_memory/repositories/erased_turns.py` (469 lines, must shrink or stay under 500)
      `memory/memtrunk_memory/repositories/capture_inbox.py` (221 lines)
      `memory/memtrunk_memory/repositories/erase_guard.py` (262 lines)
      `memory/memtrunk_memory/repositories/digest_backlog.py`
      `memory/tests/test_project_runs_captured.py` (new)
      `memory/tests/test_stored_place_writes.py`
      `memory/tests/test_keep_place_retention.py` (435 lines)
      `memory/tests/test_session_memory_reader_census.py` (839 lines, must not grow)
      `memory/tests/keep_place_pg_cases.py`
      `memory/tests/test_digest_queue_pg.py`
    - **Parallel-safe:** no. It depends on Phase 1 through the census test.
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - A turn with no project behind a captured turn of project C goes to no digest of another project, also when that captured turn has no memory row.
      - A test covers the order A, short turn of C, turn with no project, with Deep memory on for A and off for C.
      - The same order stays correct after the capture retention sweep.
      - The parked expiry and the waiting count use the same place as the digest run.
      - `require_place` uses the same place as the digest run.
      - The erase results do not change.
      - A PostgreSQL measurement of a long session shows near-linear growth. Each statement stays under the statement timeout of the memory pool.
    - **Tests to Write:** digest run order, order after the sweep, parked expiry, waiting count, sweep stores the place, failed delete stores none, PostgreSQL lock order and placing.

**Phase outcomes**
- Phase 1: APPROVED and committed. Files: `retention_skip.py`, `stats.py`, four test files, `memory/README.md`.
- Phase 1 open item (MINOR): on PostgreSQL, about 262,000 waiting client texts or more can hit the statement timeout. Phase 2 splits the id list.
- Phase 2: APPROVED after two revision cycles and committed. New module `turn_history.py`. The capture sweep stores places before it deletes. The open item of Phase 1 is fixed.
- Phase 2 changes beyond the plan: retention batches take one lock first, a capture sweep error no longer skips the other sweeps, and `_waits_in` uses one index probe for each session.
- The PostgreSQL measurement passed the bar: near-linear growth and each statement at 100,000 captured turns under 1 s.
- Test move: the new PostgreSQL cases are in `places_lock_pg_cases.py`, which a CI file imports.
- Final review: one revision cycle for two changelog sentences, then APPROVED on the merged tree.
- `develop` was merged twice. The one conflict was in `CHANGELOG.md`.

**Risks/Followups**
- A captured turn with no memory row sorts after a stored row with the same timestamp. In such a tie a loose turn can keep the earlier project (`memory/memtrunk_memory/repositories/erased_turns.py:76`). Phase 2 checks whether equal timestamps are realistic.
- The archive table has no index for user and session (`memory/memtrunk_memory/shared/models.py:1082`). The measurement shows the cost.
