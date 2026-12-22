# Plan: make the archive erase test see a late lock waiter

**Issue:** https://github.com/pythonlessons/memtrunk/issues/59
**Autonomy:** L3
**Branch:** test/archive-pg-lock-wait

## Problem

`memory/tests/test_memory_archive_pg.py` can fail with `no statement waited on a row lock`.
The helper reads `pg_stat_activity` in one transaction. PostgreSQL keeps the list of backends from
the first read until the transaction ends. A statement on a connection that opens later stays
invisible. Phase 1 proves this first.

## Phase 1: fix the wait helper

- **Risk:** LOW
- **Files-touched:**
  - memory/tests/test_memory_archive_pg.py
  - CHANGELOG.md
- **Parallel-safe:** yes
- **Leaves system working:** YES
- **Acceptance criteria:**
  - A reproduction shows that the old helper misses a waiter that starts after its first read.
  - Each poll of the new helper reads current state. The number of polls is bounded.
  - CHECK: run `python -m pytest tests/test_memory_archive_pg.py -q` in `memory/` against a
    PostgreSQL 16 server with pgvector. EXPECT: all tests pass and none is skipped.
  - A mutant that removes the guard of the erase makes the test fail.
