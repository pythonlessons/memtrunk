# Plan: the recall switch holds for saved blocks, for the entity tools and for a direct write

**Issues:** https://github.com/pythonlessons/memtrunk/issues/181, https://github.com/pythonlessons/memtrunk/issues/182 and https://github.com/pythonlessons/memtrunk/issues/183
**Autonomy:** L3 (approved by the owner)
**Risk:** MEDIUM
**Branch:** `fix/switch-on-saved-data`

## Phase 1: a saved block (181)

- **Risk:** MEDIUM
- **Files-touched:** `memory/memtrunk_memory/injection/ledger_erase.py`, `ledger.py`, `share_check.py`, `recall_injection.py` (must not grow), `loop_reading.py`, tests
- The saved block records the project of each row in it, also of rows that a hop added and of rows that a parent block gave.
- Before the block goes out again, the scope of the request decides about each recorded project, by the rule of a new recall. When one is off, the block is dropped and the request runs its own recall. A side request then sends no saved block and writes nothing.
- A block whose rows have no record is not sent while the user has a project that is off.
- The check needs no new database statement, because the request reads the switches already.
- **Acceptance criteria:**
  - After a user turns recall off for a project, no later request of a running session sends a saved row of it. This holds in the same project, in another project, with no project and in a directory with its own setting on.
  - It holds for a side request, for the copy to a subagent and for a block that a hop saved, for a plain key and for a linked key.
  - A session without such a change sends the same bytes and the same database statements as before.

## Phase 2: the entity tools (182)

- **Risk:** MEDIUM
- **Files-touched:** `memory/memtrunk_memory/admin/mcp.py`, `memory/memtrunk_memory/repositories/stats.py` or a new small module next to it, tests
- `memory_entities` and `memory_graph` leave out an entity or a relation when each note behind it belongs to a project that is off. A count shows only the notes that stay.
- The console reads of the owner do not change.
- A user with no project that is off gets the same statements as before.
- **Acceptance criteria:**
  - With recall off for a project, a call with no project or with another project returns no entity and no relation that only this project gave.
  - An entity or a relation that another project gives too stays, and its count holds only the notes of the open projects.
  - The rule holds for linked keys.
  - The page size counts after the filter.

## Phase 3: a direct write (183)

- **Risk:** LOW
- **Files-touched:** `memory/memtrunk_memory/ingestion/direct_ingest.py`, tests
- The check before a direct write uses the same scope as recall, so it follows parent folders and project links.
- **Acceptance criteria:**
  - A write for a subfolder or a linked directory of a project that is off is refused.
  - A nearer setting that is on allows the write.
  - A write without the consent check does not change.
