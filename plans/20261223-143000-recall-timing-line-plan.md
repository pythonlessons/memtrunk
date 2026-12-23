# Plan: one timing line for each recall

**Branch:** feat/recall-timing-line
**Risk:** MEDIUM
**Test gate:** targeted. CI runs the full suite.

## Objective

An operator can read from the log where the time of one recall goes. The service has the stage times of `recall()` in memory only, and it has no number for the wait on a database connection.

## Behavior

- Each recall writes one INFO line, from the outermost entry point: the recall block, a hop, `memory_recall`, the admin recall or a direct call of `recall()`.
- The line holds a fixed label for the entry point and `name=number` fields. It holds no query, no memory text, no user, no project and no error text.
- The fields are the time of the whole request, each stage of `recall()`, the scope and the selection, the wait for a pool connection, the wait for a recall thread, counts and flags.
- The line also appears when a recall fails, stops at its deadline or is cancelled. Flags say which one.
- A request that only replays a saved block, or that a gate closes, writes no line.
- No setting. The replies, the metrics snapshot and the stored rows do not change.

## Phases

1. **Make room.** Move code out of `injection/recall_injection.py` with no behavior change. Risk: LOW.
2. **Timing.** Add the wait stages, the outcome flags and the line. A recall gets its own collector, and it adds its numbers to an enclosing one. Risk: MEDIUM.
3. **Docs and changelog.** Risk: LOW.

## Files

- `memory/memtrunk_memory/shared/recall_timing.py`, `shared/_recall_executor.py`, `shared/platform/engine.py`
- `memory/memtrunk_memory/retrieval/recall.py`, `injection/recall_injection.py`, `injection/loop_reading.py`, `admin/reads.py`
- `docs/troubleshooting.md`, `CHANGELOG.md`, tests

## Acceptance criteria

- One recall gives exactly one line on each entry point, also when it fails, stops at its deadline or is cancelled.
- A test puts marker text in the query, the memory, the user id, the project and an exception, and none of it is in the line.
- The wait for a pool connection is above zero when the pool is full.
- `recall.py` and `recall_injection.py` do not grow.
- `ruff` and `mypy` pass.
