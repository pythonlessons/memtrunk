# Completion report: faster memory package tests

## Result

Parts of the memory tests run faster. No base test id is missing and no assertion is removed. An independent review approved the change.

## Changes

- The rejection cases of the warm local service share one service process.
- The hidden row recall tests build the HNSW index after the seed.
- The warm local service imports no Alembic when it starts with SQLite.
- The opt-in plugin `tests.pg_workers` points each test worker at its own PostgreSQL database.
- The lock queries of the tests read the current database only.

## Faults found and fixed during the work

- The shared service started with a short client timeout, because a module fixture starts before the function fixtures. The fixture now sets the client timeout itself.
- Two test workers used one fixed database name in `test_memory_custom_plan_pg.py`. The name is now unique.
- The startup test did not cover a SQLite schema start. It does now.

## Measurements

All runs used one machine under heavy and changing load. Base and changed runs alternated, except where a row says single sample. Wall times vary by a factor of two or more. No series ran again after the review fix, which changed only a test file and the changelog.

Median seconds:

| Measured part | Pairs | Wall base | Wall changed | CPU base | CPU changed |
|---|---|---|---|---|---|
| Moved rejection cases | 5 | 35.97 | 12.55 | 18.54 | 3.69 |
| Whole `test_local_service.py` | 3 | 100.40 | 84.00 | 54.64 | 42.64 |
| Recall legs file | 3 | 134.43 | 37.34 | not comparable | not comparable |
| Import of `local_service` | 9 | 3.29 | 3.65 | 1.320 | 1.178 |
| Service start until stop | 9 | 2.94 | 3.56 | 1.525 | 1.412 |

- The recall legs setup fell from a median of 130.08 s to 32.07 s. The database server does this work, so client CPU time does not show it.
- The Alembic change shows no wall time gain. It saves about 0.1 s of CPU time.
- One changed run of the whole local service file was slower in wall time than its base run. Its load was higher.

PostgreSQL files, wall seconds, single samples:

| Files | Base serial | Changed serial | Changed with two workers |
|---|---|---|---|
| Retention and archive | 406.6 | 447.5 | 245.9 |
| Recall legs, custom plan, hidden row counts, md5 index | 190.4 | 107.5 | not measured |

The worker comparison is incomplete. CI runs the PostgreSQL files one after another, so the plugin does not change the CI time.

## Test ids and assertions

The collected ids of the base all exist after the change. The new ids are:

- `test_local_startup.py::test_local_service_loads_alembic_only_for_the_schema_history`
- `test_pg_workers.py::test_each_worker_uses_its_own_clone_before_collection`
- `test_pg_workers.py::test_migration_module_reads_worker_url_during_collection`
- `test_pg_workers.py::test_workers_refuse_other_targets`, three parameters
- `test_package_self_contained.py`, three guard cases for each of the three new files

Three `assert running.hello() is not None` lines are now `assert rejected.hello() is not None`.

## Controls

Each control used a copy with one item broken. The named check failed on each copy.

- An eager Alembic import in either product module fails the startup test.
- The Alembic command import above the SQLite early return fails the startup test.
- Each removed refusal condition of the plugin fails its refusal case.
- A rejected case that reaches a tool, stops the service or replaces it fails the teardown.
- A missing or different HNSW index fails the new assert.
- The old lock queries see a lock of a second database. The new queries do not.

## Checks

Test gate: targeted, full suite left to the CI of the pull request.

- Test files that name the two changed product modules: 1583 passed, exit 0.
- Changelog readers, package self-contained, plugin, startup and launcher tests: 4334 passed, 23 skipped, exit 0.
- PostgreSQL advisory lock tests and the two changed lock cases: 60 passed, no skip, exit 0.
- Review runs on PostgreSQL: advisory lock, recall legs and custom plan files, 71 passed, no skip, exit 0.
- Startup test after the review fix: 1 passed, exit 0.
- `ruff` and `mypy` passed.

Not run locally, left to CI:

- The full memory suite and the other supported Python versions.
- The remaining PostgreSQL files and cases of the CI job.
- The embedder tests. The embedder did not change.

No CI job runs the PostgreSQL files with `-p tests.pg_workers`. The local runs cover only a part of them in that form.

## Known limits

- After one failing rejection case, later cases of the module also fail at teardown.
- A killed run can leave one `mtplan_` database on a local server.

## Follow-ups

| Item | Result |
|---|---|
| `python -m memtrunk_memory` still imports `alembic.util` | not filed: low risk |
| A CI step must create the worker databases before the PostgreSQL files can run in parallel | not filed: low risk. A maintainer decides. Recommendation: measure the whole set with two workers first, because the current comparison is incomplete. |
| Cascading teardown failures and a leftover database, see Known limits | not filed: low risk |

Revision cycles: 0
Reflection rows written: 0
