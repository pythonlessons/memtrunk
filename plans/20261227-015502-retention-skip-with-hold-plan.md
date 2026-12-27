# Plan: the retention skip runs with a registered retention hold

**Autonomy:** L3
**Branch:** fix/retention-skip-with-hold

## Fault

`repositories/retention_skip.py` skips no turn when an extension registers a retention hold.
With a hold, enrichment makes a deleted memory again. The next sweep deletes it again.
Recall can read it in between.

## Design

- The hold is a predicate over `SessionMemory`, so it keeps rows that exist.
- A turn that the skip reads has no memory row. A hold by row id cannot keep a row that does not exist.
- The skip therefore runs while a hold is registered.
- A hold can also keep a row that enrichment has not made yet, such as all rows of one user.
  Such an extension sets the new optional field `retention_hold_turns`.
  It returns a predicate over `MemoryCaptureTurn`.
- The skip takes only the turns for which that predicate is false. A NULL keeps the turn.
- The field counts only for the extension whose `retention_hold` applies.

## Phase 1

- **Risk:** HIGH (retention of stored data and a public extension contract)
- **Files-touched:**
  - `memory/memtrunk_memory/repositories/retention_skip.py`
  - `memory/memtrunk_memory/shared/extensions.py`
  - `memory/tests/test_enrichment_retention_skip.py`, or a new test file next to it
  - `memory/README.md`
  - `CHANGELOG.md`
- **Parallel-safe:** no (only one phase)
- **Leaves system working:** YES
- **Acceptance criteria:**
  1. With a hold by row id, an old turn gets no memory row. The sweep keeps the held row.
  2. With `retention_hold_turns`, a covered old turn gets a row. An old turn outside it gets none.
  3. A NULL turn predicate keeps the turn enrichable.
  4. A second extension cannot add a turn predicate to the hold of the first.
  5. Each new guard has a mutant that makes a test fail.

## Phase 1 outcome

- Review verdict: APPROVED. The two MINOR documentation gaps are fixed.
- One change to the design. The skip uses `coalesce(predicate, true) IS false`.
  `predicate IS false` gave wrong PostgreSQL SQL for a negated column, so a NULL would skip the turn.
- `ingestion/backlog_cursor.py` also changed, in its docstring only.
- The new tests are in `memory/tests/test_retention_skip_hold.py`.

## Risks and follow-ups

- An outside extension whose hold keeps rows that do not exist yet must now set the new field.
  The changelog says so.
- A turn predicate that changes at run time reaches skipped turns at the next backlog rescan.
