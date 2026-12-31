# Plan: faster memory package tests

## Objective

Make the tests of the memory package faster. Keep every test and every assertion.

## Scope

- In: `memory/` code and tests, and one `CHANGELOG.md` entry.
- Out: CI workflow files, test time limits and the embedder package.

## Changes

1. Import Alembic only when the schema history is needed. A SQLite start does not need it.
2. Let the request rejection cases share one local service process.
3. In the hidden row recall tests, build the HNSW index after the seed, not during it.
4. Add an opt-in pytest plugin that gives each PostgreSQL test worker its own database. Scope the lock queries of the tests to the current database.

## Phase 1: change, measurement and checks

- Risk: MEDIUM. Change 1 touches the startup code of the service.
- Files-touched:
  - `memory/memtrunk_memory/shared/data_migration.py`
  - `memory/memtrunk_memory/shared/platform/migrations.py`
  - `memory/tests/conftest.py`
  - `memory/tests/local_service_support.py`
  - `memory/tests/test_advisory_lock_pg.py`
  - `memory/tests/test_hidden_row_recall_legs_pg.py`
  - `memory/tests/test_local_service.py`
  - `memory/tests/test_migration_revisions_pg.py`
  - `memory/tests/pg_workers.py`
  - `memory/tests/test_local_startup.py`
  - `memory/tests/test_pg_workers.py`
  - `CHANGELOG.md`
- Parallel-safe: no.
- Leaves system working: YES.
- Acceptance criteria:
  - Each test id of the base exists after the change. Each new id is listed.
  - No assertion of the base is removed or made weaker.
  - Each speed claim has a measurement before and after on one machine. A single sample has that label.
  - Each new guard has a control that fails without it.
  - The PostgreSQL files of the CI job pass with no skip on a disposable database.
  - `ruff` and `mypy` pass with the commands of `CLAUDE.md`.
  - The public surface test and the secret scan pass.

## Risks

- A shared service can carry state from one case to the next.
- A module fixture starts before the function fixtures. The shared service can get another environment.
- The deferred imports can change the order of the startup work.
- The load of the machine changes the measured wall time.
