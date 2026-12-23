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
- A row that another transaction holds does not count as written. The next recall that shows the row tries again.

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

The rows come from a pool of 1,500. Some rows already had a stamp of the day from an earlier run.

**Whole recalls with the write:** `develop` against this branch with the setting on. Rate per second and p95, both sides of each run in turns:

| Run | 10 at once | 50 at once |
|---|---|---|
| New day, two equal versions | 9.7 (1.9 s) and 9.9 (1.7 s) | 7.1 (12.3 s) and 8.4 (13.4 s) |
| New day, each recall writes / daily | 7.3 (3.4 s) / 11.0 (1.8 s) | 12.8 (5.8 s) / 13.9 (5.3 s) |
| Same day, two equal versions | 13.2 (1.6 s) and 12.9 (1.5 s) | 13.2 (5.6 s) and 12.8 (5.7 s) |
| Same day, each recall writes / daily | 5.7 (5.1 s) / 9.3 (2.1 s) | 13.5 (7.0 s) / 18.8 (4.6 s) |

- "New day" gives each load of 15 s a day of its own, so the daily mode writes each shown row once in that load. Rows still repeat inside a load, so this is not the worst case. When no row repeats in a day, the daily mode writes as often as the default and also reads first. No run measured that case.
- "Same day" starts with rows that already have a stamp of the day, so the daily mode writes almost nothing. This is the best case.
- The daily mode was faster in all four pairs, by 9% to 64%. Two equal versions in one run differed by 2% to 17%. Between runs, `develop` at 10 at once moved from 5.7 to 13.2 recalls per second. So these runs do not prove the size of the gain. The gain of 9% (new day, 50 at once) is inside the noise.
- Database CPU for each recall fell from 158 to 102 ms and from 84 to 75 ms on a new day, and from 169 to 114 ms and from 79 to 60 ms on the same day (10 and 50 at once).

## Evidence

- Targeted files at `c71b5d3`: 3671 passed, 17 skipped, exit 0. After the review fix, the changed files: 50 passed, exit 0.
- 22 files for access, retention, sharing, isolation and recall on the merge with the current `develop`: 3637 passed, 17 skipped, exit 0.
- On PostgreSQL: `test_memory_retention_pg.py` 56 passed and `test_project_share_pg.py` 3 passed, both exit 0.
- `ruff` and `mypy` pass, and Alembic has one head.

## Reviews

Revision cycles: 2
Reflection rows written: 2

The review found a wrong sentence in the docs about the time after the setting goes off, and no test with more rows than one slice. Both are fixed, and the second pass approved the code. The last pass approved the merge with `develop`, which includes the organization rule for shared projects. It found that this report drew too much from the first load test, so that test ran again. The report now uses its corrected wording.

## Known limits

- Each process that shares the database needs the same value. The docs explain why.
- After the setting goes off, daily stamps stay until the next recall of the row. For one grace window, a row can then expire or decay up to one day early. A new access weight or a candidate scorer has the same effect.
- On SQLite, a new row can get the id of a deleted row and then miss its stamp for one day.
