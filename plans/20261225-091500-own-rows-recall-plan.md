# Plan: a recall for the rows of the caller alone

**Issue:** https://github.com/pythonlessons/memtrunk/issues/156
**Autonomy:** L3 (approved by the owner)
**Risk:** LOW
**Branch:** `feat/own-rows-recall`

## Design

- The recall request has a new boolean field `own_rows_only`, and the tool `memory_recall` has the argument `own_rows_only`. The default is false.
- With the option, the share scope stays at the caller. So the search, the ranking and the character budget see only rows of the caller, and a hop of that recall does too.
- The reply holds `own_rows_only: true` when the option was applied, and the tool result holds `ownRowsOnly: true`. Without the option, the reply does not change.
- A saved block can hold rows of other members from an earlier request. A request with the option does not send such a block. It drops it and runs its own recall. A side request sends no saved block then.
- `/v1/recall` refuses a request with a field that it does not know, with status 422. So a client that uses a later option against an older service gets an error. The tool keeps its present rule for unknown arguments. Its result shows if the option was applied.

## Phase 1

- **Risk:** LOW
- **Files-touched:** `memory/memtrunk_memory/shared/memory_service_wire.py`, `injection/recall_injection.py` (must not grow), `injection/share_scope.py`, `injection/share_check.py`, `admin/wire.py`, `admin/mcp.py`, `memory/README.md`, `docs/`, `CHANGELOG.md`, tests
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Acceptance criteria:**
  - A recall with the option returns only rows of the caller, with the full ranking and budget for them. The result is the one of the same recall outside a pool.
  - The reply shows that the option was applied.
  - The service refuses a recall request with an unknown field, and a test proves it.
  - A recall without the option does not change, also in its bytes on the wire.
  - With the option, no saved block, no subagent copy, no side request and no hop holds a row of another member.
