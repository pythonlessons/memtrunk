# Plan: the recall switch holds for the linked keys of a project

**Issues:** https://github.com/pythonlessons/memtrunk/issues/149 and https://github.com/pythonlessons/memtrunk/issues/150
**Autonomy:** L3 (approved by the owner)
**Risk:** MEDIUM
**Branch:** `fix/linked-recall-switch`

## Rule

The recall switch uses the rule of Deep memory for linked keys (`shared/linked_deep.py`):

1. A setting that is at least as near as the linked directory wins, on or off.
2. Else a linked key that is off turns the project off.
3. Else the nearest parent folder decides, then the default. The default of recall is on.

A linked key that is on turns nothing on.

## Design

- The rule becomes one function for both switches. Deep memory gives the same answers as before.
- A scope resolves each linked key once, when it loads. A linked key without a setting of its own then gets its resolved state in the two sets of the scope. After that, the present search for the nearest parent folder gives the answer of the rule for each project. So the wire format of the scope stays the same, and a hop, a row filter and the live sessions need no change.
- A scope with no closed setting or no link does no extra work.
- Each member of a shared project gets the same step with the links of that member.
- The tools `memory_entities`, `memory_graph` and `memory_status` read the same scope.
- The view of the waiting work counts a turn with no project under the project that the worker gives it. It splits the counts with the links of the user.

## Phase 1: the recall switch (149)

- **Risk:** MEDIUM
- **Files-touched:** `memory/memtrunk_memory/shared/linked_deep.py`, a new `memory/memtrunk_memory/shared/linked_inject.py`, `memory/memtrunk_memory/repositories/principals.py`, `memory/memtrunk_memory/injection/share_scope.py`, `memory/memtrunk_memory/admin/mcp.py`, tests, `memory/README.md`, `docs/`, `CHANGELOG.md`
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Acceptance criteria:**
  - Recall off on a git key stops the recall under each linked directory and its subfolders. This holds for the recalled block, a saved block, `memory_recall`, a hop, the hook output and the live sessions.
  - A nearer setting of the directory itself wins, on or off.
  - A linked key that is on does not open a project that is off.
  - The rule holds for each member of a shared project with the links of that member.
  - The resolved scope gives the same answer as the rule for random links, settings and projects.
  - A PostgreSQL test and a SQLite test cover it, with `AUTH_ENABLED` on and off.

## Phase 2: the view of the waiting work (150)

- **Risk:** LOW
- **Files-touched:** `memory/memtrunk_memory/admin/reads.py`, `memory/memtrunk_memory/repositories/stats.py`, tests, `CHANGELOG.md`
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Acceptance criteria:**
  - The view and the worker give the same answer for a linked project, for a project that is off and for a turn with no project.
  - One test compares both on the same rows.
  - A user with no turn without a project pays at most one short extra read.

## Not in this change

The enrichment of new turns still reads each project key alone. A turn below a linked key that is off is still stored and embedded, and no recall shows it.
