# Plan: a shared item names the project of the request

**Autonomy:** L3 (approved by the owner)
**Risk:** MEDIUM
**Branch:** `fix/shared-item-project`

## Goal

A `memory_recall` item of another pool member names the project that the caller asked for. Each field of a shared item has a decision.

## Fields of a shared item

| Field | Decision |
|---|---|
| `id`, `ts`, `score` | Stay |
| `tier`, `role` | Stay. Both have a closed set of values |
| `content` | Stays. It is the note |
| `project` | The project of the request |
| `knowledgeType` | Stays when it is one of the known types. Another label becomes `null` |
| `sessionId` | `null`, as before |
| `shared` | `true` |

An item of the caller keeps each value.

## Phase 1

- **Risk:** MEDIUM
- **Files-touched:** `memory/memtrunk_memory/injection/share_check.py`, `memory/memtrunk_memory/injection/recall_injection.py`, `memory/memtrunk_memory/retrieval/recall.py`, a new module `memory/memtrunk_memory/retrieval/shared_rows.py`, `memory/README.md`, `CHANGELOG.md`, `memory/tests/test_shared_item_fields.py`, `memory/tests/test_package_self_contained.py` only if a list of modules needs it
- **Parallel-safe:** no
- **Leaves system working:** YES
- `recall.py` has 1564 lines and `recall_injection.py` has 1980 lines. Neither file grows. The filter for pooled rows moves from `recall.py` to the new module.
- **Acceptance criteria:**
  - A test compares the full set of fields of a shared item with a table of decisions. A new field fails the test until the table has it.
  - A shared item names the project of the request, also when the row has another key of the same project.
  - A free label of another member appears in no item, in no recalled block, in no hop and in no hook output. The line of the note then shows the role.
  - An item and a line of the caller do not change.
  - Without a pool, recall gives the same result as before.
  - Each guard has a mutant that makes a test fail.
