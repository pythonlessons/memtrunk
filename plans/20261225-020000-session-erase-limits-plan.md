# Session erase: large sessions, shared relations and deadlocks

**Issues:** #69, #122, #134, #86, #131
**Branch:** fix/session-erase-limits
**Autonomy:** L3 (the owner approved the run)
**Risk:** HIGH, because these paths delete stored data

## Goal

An erase of a session works for a session of any realistic size. It keeps a relation that another
session also states. It runs again when PostgreSQL ends it because of a deadlock.

## Phase 1: the erase

- **Risk:** HIGH
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Files-touched:**
  - `memory/memtrunk_memory/repositories/session_lineage.py` (new, takes the closure code)
  - `memory/memtrunk_memory/repositories/session_erasure.py` (497 lines, must shrink)
  - `memory/memtrunk_memory/repositories/graph.py` (313 lines)
  - `memory/memtrunk_memory/repositories/erase_guard.py`
  - `memory/memtrunk_memory/repositories/restatement.py` only if a large id set needs it
  - `memory/memtrunk_memory/admin/sessions.py`, `memory/memtrunk_memory/admin/projects.py`
  - `memory/memtrunk_memory/_facade/erasure.py` (text only)
  - tests in `memory/tests/`, `memory/README.md`, `docs/upgrading.md`, `CHANGELOG.md`

### Rules

1. **Size (#69).** The erase holds only row ids in memory. It reads source lists in pages with a
   text budget and keeps none of them. The caps of 5000 rows, 5000 relations and 20000 source ids
   go. One bound stays: at most 200,000 rows in one erase. That is the largest
   size that was measured under the 5 second statement limit of PostgreSQL.
2. **Mixed lineage (#69).** The rule for memory rows does not change. The erase checks the whole
   set before its first write, so a refusal deletes nothing.
3. **Shared relation (#122).** After the memory rows are gone, each relation that names one of them
   keeps only the sources that still exist for the user. With no such source, the relation goes.
   - The weight returns to the default 0.5. A row keeps only the highest weight of its sources, so
     the weight of one source is not known.
   - `tvalid` stays empty when it was empty. Else it becomes the earliest `ts` of the remaining
     sources. `createdAt` becomes the earliest `enrichedAt` of the remaining sources.
   - A closed relation stays closed, with its end and its successor. An erase does not undo a
     correction.
   - A missing source no longer makes the erase refuse for a relation. A relation holds no text,
     and a missing source supports nothing. A malformed source list still refuses.
4. **Deadlock (#134).** The session erase and the project delete run their transaction again when
   PostgreSQL reports a deadlock, three attempts in all.
5. **Two-level chain (#86).** Tests only.
6. **Time (#131).** The README states the accepted limit and the measured times.

### Acceptance criteria

- A session with more than 5000 rows, more than 5000 relations and one digest with more than 20000
  source ids erases, on SQLite and on PostgreSQL. Rows of other sessions, projects and users stay.
- Mixed lineage in such a session refuses, and no row changes.
- Both erase orders of a shared relation are tested on both databases.
- A PostgreSQL test makes a real deadlock with two connections, and the erase succeeds.
- Each guard has a test that fails without it.

## Risks and follow-ups

- The project delete, the retention sweep and the other delete paths still keep relations. Issue 88
  covers them in the next pull request. It uses the function of rule 3.
- No migration.
