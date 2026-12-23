# Plan: write the last access of a memory once a day

**Branch:** feat/daily-access-write
**Risk:** HIGH (retention and decay read the field)
**Test gate:** targeted. CI runs the full suite.

## Objective

Each recall that shows memories updates `accessCount` and `lastAccessedAt` of every shown row. The table has many indexes, so one small update can write to all of them. An operator can now limit this to one write for each row and UTC day.

## Setting

`memoryAccessWriteDaily` (env `MEMORY_ACCESS_WRITE_DAILY`), default `false`. With `false`, each recall writes, as before.

## Readers of the two fields

| Reader | Field | What the daily write does |
|---|---|---|
| Access term of the ranking (`memoryAccessWeight`, default 0) | both | Needs the exact values. While the weight is above 0, each recall writes, and the setting has no effect |
| Candidate scorer, when one is active | both, as features | Needs the exact values. The setting has no effect while a scorer is active |
| Decay grace (`memoryDecayAccessGraceDays`) | `lastAccessedAt` | The cutoff moves back to the start of its UTC day. A row that counts as used today still counts as used |
| Retention grace of the sweep | `lastAccessedAt` | The same |
| Candidate features of an injection event, archive and export | both | They show the stored values. The count is then the number of days with an access |

The grace cutoffs move back only while the setting is on. A row can then stay up to one day longer. It never goes earlier.

## Rules

- A row that another transaction holds is not waited for. It does not count as written, so the next recall tries again.
- The process remembers the rows that already have the stamp of the day. A recall that shows only such rows opens no database connection for the write.
- The write starts after the recall ends, as before.

## Files

- `memory/memtrunk_memory/retrieval/access_write.py` (new), `repositories/session_memory.py`
- `memory/memtrunk_memory/injection/recall_injection.py`, `injection/mcp_recall_record.py`
- `memory/memtrunk_memory/ingestion/consolidation.py`, `ingestion/enrichment.py`
- a settings module for the access fields, `memory/.env.example`, `docs/`, `CHANGELOG.md`, tests

## Acceptance criteria

- With the default, the statements are the same as before.
- With the setting on, two recalls of the same row on one UTC day write it once. The first recall of the next day writes again.
- With an access weight above 0, each recall writes, and the scores are the same as with the setting off.
- For each reader in the table, a test compares the result of the rule with both write modes.
- No large file grows.
