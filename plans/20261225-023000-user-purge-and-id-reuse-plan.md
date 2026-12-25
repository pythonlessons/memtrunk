# User purge and the reuse of a deleted memory id

**Issues:** #115, #95, #70
**Branch:** fix/user-purge-and-id-reuse
**Autonomy:** L3 (the owner approved the run)
**Risk:** HIGH, because the change deletes stored data and rebuilds a table of an existing SQLite file

## Goal

A user purge leaves no row that an add-on stored while the purge ran. A purge that stops part-way
leaves no child row of a deleted memory. SQLite never gives the id of a deleted memory to a new row.

## Phase 1: the purge and the ids

- **Risk:** HIGH
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Files-touched:**
  - `memory/memtrunk_memory/repositories/purge.py` (321 lines)
  - `memory/memtrunk_memory/shared/extensions.py` (docstrings of the contract)
  - `memory/memtrunk_memory/shared/models.py` (one table argument and docstrings)
  - `memory/memtrunk_memory/shared/platform/sqlite_ids.py` (new, the table rebuild)
  - `memory/memtrunk_memory/shared/platform/migrations.py` (the call)
  - tests in `memory/tests/`, `memory/README.md`, `docs/upgrading.md`, `CHANGELOG.md`

### Rules

1. **Add-on rows (#115).** A hook checks its sources under the erase lock before it stores a row.
   The purge calls `erase_user` of the provider in the transaction that deletes the last source
   rows, under the same lock. After that commit, no hook finds a source. The contract says that the
   call can come more than one time, so it must be safe to repeat.
2. **Child rows (#95).** Each batch of memories deletes its chunks, concepts and mentions in its own
   transaction.
3. **Ids (#70).** `session_memory` uses AUTOINCREMENT on SQLite. An existing file gets a rebuilt
   table. The sequence starts above the highest id that is in use or that a stored reference names.
   No Alembic revision, because that history is PostgreSQL only.

### Acceptance criteria

- A test shows the leftover add-on row on the old code, for each source that a hook can check.
- A purge that stops after any batch leaves no chunk, concept or mention of a deleted memory.
- An old SQLite file with data keeps every row, index, trigger and search result after the rebuild.
- A rebuild that is interrupted leaves the old file usable, and the next start finishes the work.
- After the rebuild, a deleted highest id is not used again, also across a restart.
- Each guard has a test that fails without it.

## Risks and follow-ups

- An id that SQLite used again before this change cannot be found later. The parent rule of the
  session erase stays strict for that reason.
- No migration.
