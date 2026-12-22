## Plan: Remove entities that an erase leaves with no mention

A delete path removes entity mentions but keeps the entity rows, so erased names stay readable. One shared helper in `repositories/graph.py` removes the mentions, corrects the count and deletes the unused entities. Every mention delete path uses it.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/62
**Worktree:** `.claude/worktrees/entity-orphan-cleanup`
**Branch:** fix/entity-orphan-cleanup

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Test gate:** targeted
**Changelog:** file

**Assumptions:**
- `mentionCount` of a kept entity becomes the number of its remaining mention rows.
- An entity that a relation still names stays. The project delete keeps relations on purpose.
- No migration. No cleanup of rows that already exist.

**Phases: 1**

1. **Phase 1: reconcile entities on every mention delete**
    - **Objective:** After a delete, an entity with no mention and no relation is gone. A kept entity has the correct count.
    - **Risk:** MEDIUM. The deleted rows are derived index rows that nothing references. The change also adds row locks to the entity upsert.
    - **Files-touched:**
      - `memory/memtrunk_memory/repositories/graph.py` (201 lines)
      - `memory/memtrunk_memory/repositories/session_erasure.py` (461 lines)
      - `memory/memtrunk_memory/repositories/session_memory.py` (3876 lines, must not grow)
      - `memory/memtrunk_memory/ingestion/consolidation.py` (3071 lines, must not grow, added in revision 1)
      - `memory/tests/test_entity_orphan_cleanup.py` (new)
      - `memory/tests/test_memory_retention_pg.py` (203 lines, PostgreSQL cases, because CI runs this file)
      - `CHANGELOG.md`
    - **Parallel-safe:** no (single phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - After a session erase, an entity with no mention and no relation is gone.
      - An entity that other content still mentions stays. Its `mentionCount` equals its remaining mention rows.
      - The same holds after a retention or expiry sweep, a knowledge path delete, a project delete, a null-project delete and a hidden subagent row delete.
      - An entity that a relation names stays.
      - The cleanup touches only entities of the mentions that the delete removed, scoped by `userId`.
      - On PostgreSQL, a concurrent ingest that names the same entity leaves no mention without an entity row.
      - Each new guard has a test that fails when the guard is removed.
      - CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_entity_orphan_cleanup.py` in `memory/`. EXPECT: exit 0.
      - CHECK: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` in `memory/`. EXPECT: exit 0.
      - CHECK: `python -m mypy memtrunk_memory ../memtrunk_launcher` in `memory/`. EXPECT: exit 0.
    - **Tests to Write:**
      - erase removes an entity with no mention left
      - erase keeps a shared entity and sets its count
      - each other delete path removes the unused entity
      - an entity with a relation stays
      - another user with the same name stays unchanged
      - PostgreSQL: cleanup waits for a concurrent writer
    - **Steps:**
        1. Write the failing tests.
        2. Add the two helpers in `graph.py`. One deletes mentions and returns the affected ids. One locks the entities, sets the count and deletes the unused ones.
        3. Lock the existing rows in `upsert_entities`, in id order.
        4. Use the helpers at each mention delete site.
        5. Correct the comments that say a project delete keeps all entities.
        6. Add the changelog entry. Run the tests and the lint gates.

**Revision 1 (first review: NEEDS_REVISION)**
- The row locks could deadlock a delete with an entity writer. One PostgreSQL advisory lock for the entity graph replaces them.
- Writers take the lock shared. A delete takes it exclusive as its last step.
- The digest writes its graph rows last, before the commit.
- Added tests for a superseded relation, a delete that touches two users and the reversed lock order.

**Risks/Followups**
- Project delete and null-project delete keep the relations of deleted digests, so those entity names stay. `memory/memtrunk_memory/repositories/session_memory.py:3343`
- A kept entity keeps `firstSeenTs`, `lastSeenTs`, name and type that can come from erased content. `memory/memtrunk_memory/repositories/graph.py:28`
- Rows that are already unused need a one-time cleanup. The issue keeps it as a separate decision. `memory/memtrunk_memory/repositories/graph.py:28`
- A model call can span an erase. Issue #60 covers that case.
- The run for issue #61 also edits `session_erasure.py` and `CHANGELOG.md`. The second merge syncs first.

**Phase 1 outcome**
- Verdict: the second phase review and the final whole-task review both APPROVED, risk MEDIUM.
- Files: `graph.py`, `session_memory.py`, `session_erasure.py`, `consolidation.py`, two test files, `CHANGELOG.md`.
- Sync: `origin/develop` brought the issue #61 change. One conflict in `test_memory_retention_pg.py` kept both sides.
- Open: a delete can fail on the 5 s statement timeout while a writer holds the graph lock. A retry is safe.
