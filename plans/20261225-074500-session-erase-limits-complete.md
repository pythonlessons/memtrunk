# Completion report: session erase for large sessions, shared relations and deadlocks

**Plan:** `20261225-020000-session-erase-limits-plan.md`
**Branch:** fix/session-erase-limits
**Issues:** #69, #122, #134, #86, #131

Test gate: targeted (the files below), full suite left to the CI of the pull request. The pull request holds the verdict of the review.

## Result

1. **Large sessions (#69).** The caps of 5000 rows, 5000 relations and 20000 source ids are gone. One erase takes at most 200,000 memory rows. It holds row ids only, and it reads the source lists in pages. Mixed lineage still refuses, and each check runs before the first write.
2. **Shared relations (#122).** The relation stays with the sources that still exist for the user. Its weight returns to 0.5. A validity start and the creation time come from the remaining sources. With no remaining source, the relation goes.
3. **Deadlock (#134).** The session erase and the project delete run again after SQLSTATE 40P01, three attempts in all.
4. **Two-level chain (#86).** Tests cover a missing parent at level 1 and at level 2. The code already refused.
5. **Time (#131).** The README states the accepted limit with the measured times of the issue.

## Proof on the old code

- #69 and #122: 3 SQLite tests and 2 PostgreSQL tests failed with the conflict error.
- #134: without the new decorator, the real deadlock test and the simulated one fail.

## Measured erase of 200,000 rows

The data had 10,000 relations and 5,000 restated rows, with short texts and no vectors. The test machine was busy, so each number is an upper bound.

| Database | Transaction | Longest statement | Peak memory of the process |
|---|---|---|---|
| PostgreSQL 16 | 69.3 s | 3.42 s of the 5 s limit | 199 MB, 122 MB before |
| SQLite | 53.7 s | 2.15 s | 208 MB, 125 MB before |

With 500,000 rows, the first query of an earlier version passed the 5 second limit on PostgreSQL. Nobody measured that size with the final queries.

## Tests

- `tests/test_advisory_lock_pg.py` on PostgreSQL: 26 passed, exit 0.
- `tests/test_session_erase_limits.py`, `tests/test_session_erasure_lineage.py`, `tests/test_entity_orphan_cleanup.py` and `tests/test_session_memory_reader_census.py` on SQLite: 204 passed, exit 0.
- `ruff check`: exit 0. `mypy` on the final code and the full suite: left to CI.
- Each guard has a test that fails without it. Six mutants cover the points of the first review.
- A comparison of the old and the new choice of rows on about 650 random graphs found no difference for memory rows, except the removed caps.

## Review

- The first review asked for a revision. It found a query with quadratic time on PostgreSQL, a missing test of the graph lock, a missing test of the owner filter and one README sentence that claimed too much.
- All four points are fixed. Each fix has a test, except the README sentence.

Revision cycles: 1

## Limits

- A slower database can reach the statement limit below 200,000 rows. The erase then fails and deletes nothing.
- Each 500 restated rows cost one statement of about 2 seconds at 200,000 rows. Nobody measured more than 5,000 restated rows.
- PostgreSQL 13 and older versions do not hash the id array, so a large erase is slow there. Compose and CI use version 16.
- A project delete and the retention sweep do not change relations yet. Issue 88 covers that.
