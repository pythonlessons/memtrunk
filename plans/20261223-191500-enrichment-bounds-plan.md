# Plan: a cheaper enrichment tick

**Branch:** feat/enrichment-bounds
**Risk:** MEDIUM
**Test gate:** targeted. CI runs the full suite and the PostgreSQL tests.

## Objective

The enrichment worker looks for captured turns with no memory row on every tick. Turns that never become a memory stay in the table, so the search reads the whole inbox again each time, also when nothing is new. The chunk backfill does not honor the pause setting of the worker.

## Setting

The default keeps the current behavior. The key also has an environment variable.

| Key | Default | Effect when it changes |
|---|---|---|
| `memoryEnrichmentRescanMinutes` | `0` (search the whole inbox on each tick, at most 1440) | The worker remembers up to which turn id nothing is left, and starts there. It searches the whole inbox again after this time |

The chunk backfill has no new setting. It now waits for the existing `memoryEnrichmentThrottleMs` after each memory that it splits. This is a fix of a pass that ignored the pause. The admin default is 200 ms and chunk vectors are on by default, so a default install now waits.

## Rules of the cursor

- The cursor is a turn id in the memory of the process. A new turn always gets a higher id, also an imported turn with an old date.
- The cursor never passes a turn that the worker can still enrich.
- The cursor stays behind the ids of the last five minutes, because a transaction can commit a lower id late.
- A change of the content floor, of the project switches or of a user record clears the cursor. So does the rescan time, a restart and an error of a selection query.
- An error of a query that only moves the cursor leaves the cursor, and the tick goes on.
- Each tick reads the switches again for the selected turns, with the cursor on or off.
- A turn that commits more than five minutes late can wait for the next full search.
- The order of the backlog and the live lane stay the same.

## Files

- `memory/memtrunk_memory/ingestion/backlog_cursor.py` (new), `ingestion/enrichment.py`
- `memory/memtrunk_memory/repositories/session_memory.py`, `repositories/enrichment_backlog.py` (new)
- settings modules, `memory/.env.example`, `docs/`, `CHANGELOG.md`, tests

## Acceptance criteria

- With default settings, an idle tick sends the same statements as before. A tick that selects turns also reads the project switches once more.
- With the cursor on, a tick with nothing to do reads only new turns. A plan on PostgreSQL shows it.
- A test for each rule of the cursor fails when the rule is removed.
- The backfill waits after each memory when the pause is set.
- `enrichment.py` and `session_memory.py` do not grow.
