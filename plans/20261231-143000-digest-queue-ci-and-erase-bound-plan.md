**Issue:** https://github.com/pythonlessons/memtrunk/issues/230

# Plan: digest queue tests in CI, and the accepted erase bound

Related issue: https://github.com/pythonlessons/memtrunk/issues/193.

**Branch:** `test/digest-queue-pg-ci-230`

## Phase 1: digest queue tests

- **Risk:** LOW.
- **Files-touched:** `memory/tests/digest_queue_pg_cases.py` (renamed), `memory/tests/test_consolidation_statement_timeout_pg.py`, `memory/tests/test_migration_0026_consolidation_job_revive.py`, `CHANGELOG.md`.
- **Parallel-safe:** yes.
- **Leaves system working:** YES.
- **Acceptance criteria:** the PostgreSQL job of CI runs the digest queue cases. A PostgreSQL test reads old digests in pages with the `after` cursor. No test is lost. No workflow file changes.

## Phase 2: erase bound

- **Risk:** LOW.
- **Files-touched:** `memory/README.md`, `CHANGELOG.md`.
- **Parallel-safe:** yes.
- **Leaves system working:** YES.
- **Acceptance criteria:** the documentation states that the project accepts the bound of 100,000 memory rows. No behavior changes.

## Decisions

- **Digest queue tests:** a test file that CI already lists imports the cases. Other `*_pg_cases.py` files use the same pattern. So no workflow file needs a change.
- **Erase bound:** keep 100,000 rows. A larger bound held one statement at two thirds of the statement limit. The choice deletes nothing.
