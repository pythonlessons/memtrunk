# Completion report: a cheaper vector search for narrow scopes, and an index for facts

**Plan:** `20261223-164500-dense-scope-search-plan.md`
**Branch:** feat/dense-scope-search
**Risk:** HIGH. The owner merges the pull request.
Test gate: targeted, full suite left to the CI of the pull request

## Result

- On PostgreSQL, a scope of at most 8000 rows gets an exact scan. The search then returns the true nearest rows. A larger scope uses the vector index as before.
- Revision `0025_facts_hnsw_index` adds a partial vector index over the latest facts. The two fact searches use it above the cap.
- The setting `memoryDenseExactMaxRows` is the cap. The default is 8000. With 0, the recall search sends the same statements as before.
- `session_memory.py` went from 3808 to 3560 lines.

## Decisions

- The exact scan is on by default. It is not a limit, and it changes results only toward the exact result.
- The count only picks the plan. Each statement keeps every filter.
- The count costs three round trips, which added up to about 70 ms at the median for large scopes on the busy test host. So the process remembers a scope above the cap for five minutes. It never remembers a narrow scope, because an import can make it large at once.
- A search takes its connection before the count. With a full pool, the count would else wait once more for a connection.

## Numbers

PostgreSQL 16, 320,000 synthetic rows, 200,000 for the largest user, 2 CPUs for the database and the load. Both versions ran in turns on a busy host, with 30 queries for each scope. "Recall" is the share of the true 150 nearest rows that the search found.

| Scope (rows that match) | Before: p50 / p95 ms, recall | After: p50 / p95 ms, recall |
|---|---|---|
| Large user, narrow project (4,000) | 170 / 347, 0.72 | 52 / 105, 1.00 |
| Large user, small project (5,400) | 242 / 931, 0.90 | 140 / 450, 1.00 |
| Medium user, all projects (7,600) | 209 / 588, 0.92 | 119 / 265, 1.00 |
| Medium user, one project (3,000) | 51 / 119, 1.00 | 45 / 118, 1.00 |
| Small user, one project (600) | 26 / 118, 1.00 | 24 / 120, 1.00 |
| Large user, project with 13,000 rows | 35 / 114, 0.94 | 38 / 139, 0.94 |
| Large user, largest project (52,000) | 38 / 81, 0.95 | 34 / 96, 0.95 |
| Large user, all projects (191,000) | 27 / 44, 0.95 | 29 / 59, 0.95 |

Rows 1, 6, 7 and 8 come from the version that remembers wide scopes, in a quiet window. The other rows come from the version before it, in a busier window. Compare only the two values of one row.

| Whole recalls at once | Before: per second, p50 / p95 | After: per second, p50 / p95 |
|---|---|---|
| 10, two equal versions | 3.5, 1.8 / 6.9 s | 5.6, 1.5 / 3.1 s |
| 1 | 3.6, 0.21 / 0.75 s | 3.3, 0.19 / 0.89 s |
| 10 | 6.8, 1.1 / 3.8 s | 8.4, 1.0 / 2.6 s |
| 50 | 2.7, 16.6 / 21.6 s | 2.5, 17.2 / 28.2 s |

- Two equal versions differ more than the two versions here, so the load test shows no clear effect on whole recalls. The gain is in the search of narrow scopes, and in its results.
- The run with 50 at once used the version before the fix of the pool wait. It logged failed counts because of a full pool. Nobody repeated this run after the fix.

**Index build.** The index holds 62,800 fact rows and has 70 MB. The build ran next to four search loops and one write loop.

| `maintenance_work_mem` | Time | Database CPU | Search p50 before / during | Fact write p50 before / during |
|---|---|---|---|---|
| 64 MB (PostgreSQL default) | 1824 s | 1.1 cores | 385 / 525 ms | 110 / 148 ms |
| 512 MB | 753 s | 1.2 cores | 105 / 424 ms | 15 / 124 ms |
| 400 MB, no other work | 125 s | not measured | | |

The CPU values include the searches and the writes. Writes went on during the two loaded builds.

## Is the choice of the index stable?

One plan test failed in CI. In its table, each row was a fact, so the full index and the fact index had the same cost. The test now holds 100 facts and 300 other rows.

The large test table shows the choice on realistic data. `EXPLAIN ANALYZE` ran the two fact searches with bound parameters, 88 statements for each state of the statistics.

| State of the statistics | Full index | Fact index | B-tree scan |
|---|---|---|---|
| Fresh `ANALYZE` | 0 | 42 | 46 |
| Row counts at 10% of the truth | 0 | 4 | 84 |
| Row counts at 1% of the truth | 0 | 0 | 88 |
| Never counted | 0 | 42 | 46 |
| No column statistics | 0 | 0 | 88 |
| Coarse column statistics | 0 | 38 | 50 |

- No state made the planner choose the full index.
- With fresh statistics, the median time was 4.7 ms on the fact index and 2.8 ms on the B-tree. The longest times were 56 ms and 173 ms.
- With row counts that are far too low, the B-tree scan is exact but slow: 9 to 12 ms at the median and up to 2.2 s. Autovacuum normally prevents that state.

## Evidence

- The exact plan equals a brute-force result over nine kinds of scope on PostgreSQL. Without the filter for owner, project or hidden rows, these tests fail.
- `test_dense_search_gucs_pg.py`: 26 passed, exit 0. `test_nearest_semantic_facts_pg.py`: 34 passed, exit 0, before the last changes of the count.
- `ruff` and `mypy` pass, and Alembic has one head.

## Reviews

Revision cycles: 2
Reflection rows written: 2

The first review found no defect in the isolation, the results or the migration. It found a failing docs test, one wrong changelog sentence and four small points. All are fixed. A later pass found that the search for agent reports still waited twice for a full pool, and that some sentences of this report were wrong. The CI also showed that one plan test had two indexes of equal cost. These points are fixed too.

## Known limits

- The count skips some rows with no project, so an exact scan can read more rows than the cap. In a stress case with 40,000 such rows, a scan took 473 ms.
- Each new or changed fact row is written to two vector indexes.
- The two fact searches differ from before in the literal `IS TRUE`, which the new index needs.
