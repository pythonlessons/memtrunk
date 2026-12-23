# Completion report: write the last access of a memory once a day

**Plan:** `20261223-175500-daily-access-write-plan.md`
**Branch:** feat/daily-access-write
**Risk:** HIGH. The owner merges the pull request.
Test gate: targeted, full suite left to the CI of the pull request

## Result

- `memoryAccessWriteDaily` (env `MEMORY_ACCESS_WRITE_DAILY`) exists. The default is `false`, and each recall then writes both access fields, as before.
- With `true`, a row is written at most once for each UTC day.
- The setting has no effect while `memoryAccessWeight` is above 0 or a candidate scorer is active. Both need the exact values.
- No large file grew.

## Decisions

- The grace cutoffs of decay and retention move back to the start of their UTC day while the setting is on. A row can stay up to one day longer. It never goes earlier.
- The process remembers up to 50,000 rows that have the stamp of the day. A recall that shows only such rows opens no database connection for the write.
- A row that another transaction holds does not count as written. The next recall tries again.

## Readers of the two fields

The plan has the full list: the access term of the ranking, the candidate scorer, the decay grace, the retention grace, and the values in the injection event, the archive and the export. A test compares the rule of each decay and retention reader in both modes.

## Numbers

PostgreSQL 16 with 320,000 synthetic rows, 2 CPUs, one busy host. Both modes ran in turns.

**The write alone:** 300 calls with 15 rows each, two rounds.

| | Each recall writes | Once a day |
|---|---|---|
| Updated rows | 4,500 and 4,500 | 1,284 and 1,201 |
| Write-ahead log | 118 and 48 MB | 24 and 15 MB |
| Database CPU for each call | 34 and 35 ms | 18 and 16 ms |

These rounds include the first write of the day for each row. Later on a day, most calls write nothing.

**Whole recalls with the write:** the rates and times of `develop` and of this branch with the setting on.

| Recalls at once | Rate, each recall / s | Rate, daily / s | p95, each recall | p95, daily | Database CPU for each recall |
|---|---|---|---|---|---|
| 1 | 1.78 | 1.70 | 1.33 s | 1.15 s | not compared |
| 10 | 1.35 | 1.89 | 10.9 s | 9.8 s | 733 and 470 ms |
| 50 | 4.94 | 6.24 | 13.7 s | 14.7 s | 225 and 152 ms |

Two equal versions reached 1.85 and 2.01 recalls per second at 10 at once. The gain at 10 and 50 is above that noise for the rate. The p95 shows no clear gain.

## Evidence

- Targeted files at `c71b5d3`: 3671 passed, 17 skipped, exit 0. After the review fix, the changed files: 50 passed, exit 0.
- On PostgreSQL, the tests of the daily write in `test_memory_retention_pg.py` passed.
- `ruff` and `mypy` pass, and Alembic has one head.

## Reviews

Revision cycles: 1
Reflection rows written: 1

The review found a wrong sentence in the docs about the time after the setting goes off, and no test with more rows than one slice. Both are fixed, and the second pass approved the code.

## Known limits

- Each process that shares the database needs the same value. The docs explain why.
- After the setting goes off, daily stamps stay until the next recall of the row.
- On SQLite, a new row can get the id of a deleted row and then miss its stamp for one day.
