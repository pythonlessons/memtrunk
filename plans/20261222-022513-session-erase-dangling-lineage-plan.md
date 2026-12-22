**Issue:** https://github.com/pythonlessons/memtrunk/issues/61

# Plan: session erase works after retention and after a large digest

- **Autonomy:** L3 (unattended policy on, CLAUDE.md:20)
- **Branch:** fix/session-erase-dangling-lineage
- **Worktree:** .claude/worktrees/session-erase-dangling-lineage
- **Merge:** none in the first run. The issue risk is HIGH, so the run opens a PR and stops.
- **Test gate:** targeted
- **Changelog:** file

## Objective

The session erase must succeed when a parent row no longer exists. It must also succeed for one digest over 1500 turns. It must still refuse an existing parent outside the delete set.

## Cause

Both refusals are in `_closure` in `memory/memtrunk_memory/repositories/session_erasure.py`.

- The last step counts every parent id outside the delete set as a conflict. It never checks that the row exists.
- `MAX_LINEAGE_BYTES = 8192` limits one source list. A digest has no turn limit.

## Phase 1: fix the two refusals

- **Risk:** HIGH (deletion logic)
- **Files-touched:**
  - `memory/memtrunk_memory/repositories/session_erasure.py`
  - `memory/tests/test_session_erasure_lineage.py` (new)
  - `memory/tests/test_memory_retention_pg.py` (one PostgreSQL case)
  - `CHANGELOG.md`
- **Parallel-safe:** no (single phase)
- **Leaves system working:** YES

### Design

1. After the walk, collect the parent ids that are outside the delete set. Select which of them exist in `session_memory`, in `BATCH` chunks. Apply no user, project, session or state filter. Keep the query inline in `_closure`. The repair after review limits this step to the rows of the erased sessions.
2. In `_sources`, refuse an id outside `1` to `2**31 - 1`. Such a value is malformed, and the new query cannot bind a very large integer.
3. Replace the per-row byte limit with one size budget for each lineage query. Set `MAX_LINEAGE_BYTES = 16 * MAX_LINEAGE_EDGES`. Use a SQL window sum of the text length, ordered by id. Return `NULL` for a value past the budget, and refuse that row. This bounds the memory that one query loads. It does not refuse a closure that the edge cap accepts.
4. Keep the row cap, the edge cap and the cross-project descendant check. No migration.

### Acceptance criteria

- A parent id that no longer exists does not block the erase of a row of the erased sessions. It blocks a row that only the lineage reaches, and a relation.
- An existing parent outside the delete set blocks the erase. Cover another session, another project and another user.
- A session with one digest over 1500 turns erases. The turn ids start high enough that the source list is over 8192 characters.
- `delete_old(..., require_digest=True)` followed by the session erase succeeds.
- A malformed value and an over-budget value still refuse.
- Each new guard has a test that fails when the guard is removed.
- CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_session_erasure_lineage.py tests/test_session_memory_archive_erasure.py tests/test_session_memory_reader_census.py` in `memory/`. EXPECT: exit 0.
- CHECK: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` in `memory/`. EXPECT: exit 0.
- CHECK: `python -m mypy memtrunk_memory ../memtrunk_launcher` in `memory/`. EXPECT: exit 0.

## Risks and follow-ups

- A fact or a relation with a deleted parent still blocks the erase. The review showed that the first design could delete an older row through a reused id.
- SQLite can reuse the highest deleted id, so a stale source id can point to an unrelated row. This needs a migration. File it.
- A session with more than 5000 rows, or more than 20000 source ids, is still refused. File it.

## Phase outcome

- Phase 1: the implementer changed four files. The phase review found one missing test for the batch loop. Revision cycle 1 added it.
- The final review of the integrated diff follows.
- The final review of the first design is APPROVED. PR https://github.com/pythonlessons/memtrunk/pull/68 is open and not merged.
