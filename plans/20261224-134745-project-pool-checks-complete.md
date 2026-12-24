# Completion report: one pool rule for shared memory

**Plan:** `20261224-074500-project-pool-checks-plan.md`
**Branch:** fix/project-pool-rule
**Test gate:** targeted. The full suite and the other PostgreSQL tests are left to the CI of the pull request.

## Result

- A new recall, a saved recall block, a hop and `memory_recall` apply one pool rule before shared rows go out.
- A hop reads the pool that its request names in `pool_project`. Without it, a hop shows the rows of the caller only.
- A leave covers each linked key of the project. A join needs only the organization of the caller.
- Project sharing is off by default. A stored value keeps its effect.
- A recall item has the field `shared`. `POST /v1/admin/memories/owned` answers which memory ids the actor owns.
- No migration.

## Evidence

- `test_project_pool_checks.py`: 220 passed. `test_project_pool_guards.py`: 49 passed. `test_project_pool_keys.py`: 30 passed.
- `test_own_and_shared_rows.py`: 25 passed. `test_share_needs_organization.py`: 43 passed.
- `test_project_share_pg.py` on PostgreSQL: 9 passed. Two engines play two processes.
- 53 more test files that cover the change: 2008 passed.
- Each guard of the pool rule has a mutant that makes a test fail.
- `ruff check` and `mypy` pass.

## Cost on PostgreSQL

The times come from a busy machine, so the statement counts say more.

| Case | Before | After |
|---|---|---|
| Request that replays a block with shared rows | 11 statements | 13 statements |
| Request with own rows only | 11 statements | 11 statements |
| Pool read, 200 members of the organization and 2000 others | 5 statements, 336 ms | 4 statements, 165 ms |

## Review

An independent security review approved the state of commit 91282c8. This report is the only change after it.

Revision cycles: 1

## Known limits

- A memory that a member already received can also stay in the memory of that member.
- An erase that another process runs needs a restart of the other API processes. Issue 136 covers it.
- A leave covers the keys that are linked at that time.
