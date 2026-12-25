# Completion report: the retention sweep serves each user with parked turns

**Plan:** `20261225-134000-sweep-order-plan.md`
**Branch:** fix/sweep-order
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/232

Test gate: targeted (the files below), full suite left to the CI of the pull request.

## Result

A parked turn waits behind a closed Deep memory switch and expires by the normal retention rule. Now each user with such turns is served.

1. **The project of a turn is looked up one user at a time.** Before, a sweep looked up the turns with no project of all users before its first delete. With 1,000 users this took 50 to 90 seconds, and a sweep has 60 seconds.
2. **The users wait in a line.** A user leaves the line when the sweep takes it, also when a read or a delete fails. A user that a sweep did not reach keeps its place.
3. **One user gets a share.** It deletes at most 10 full batches of rows before the next user runs. It starts no new batch 10 seconds after its turn began, when it deleted a row already.
4. **The budget counts deleted rows** and not batches. The upper bound did not change.

What expires does not change. No migration, no new index and no new setting.

## The bound

Take a line of N users, and sweeps that each take at least m users, m at least 1. Each of these users is taken within ceil(N / min(m, 5)) sweeps. The 5 is the number of failed lookups in a row that ends the lookups of a sweep.

The line lives in the memory of the process. In the first sweep of a process the order is random. With a restart before each sweep there is no fixed bound, but each user has the same chance for each place.

## Measurement

PostgreSQL 16, 1,000 users, one closed project and 20 old turns for each, on a busy host with a load of 39 to 47. The new numbers come from the commit before the line. The line changes the order only.

| | Before | After |
|---|---|---|
| Users done in one sweep of 60 seconds | 21, then 0 | 84 to 136 |
| Rows deleted in one sweep | 424, then 0 | 1,756 to 2,754 |
| Users done after 8 sweeps | not measured | 828 |
| 200 users get a new turn before each sweep | not measured with 1,000 users | the last user was done in sweep 6 |

With 100 users and a budget of 10 batches, the old order served 4 users in 8 sweeps when 20 users got a new turn before each sweep.

The first read of a sweep took 0.03 to 0.06 seconds. A test on PostgreSQL shows that it reads `session_memory` through an index when few of many sessions are parked. When all sessions are parked and old, it reads the table in full.

## Evidence

| Files | Result |
|---|---|
| Parked expiry, archive and census files with two PostgreSQL files, on the commit before the line | 368 passed on SQLite, 79 passed on PostgreSQL |
| The 8 attack cases of the reviewer on that commit | 8 failed. They are the red tests for the line |
| Comparison with the old code on 20 random data sets, on that commit | the same deleted and archived turns |

- The tests of the line hold a model with many users. Some fail, some are slow, some are dormant, and some get new turns before each sweep. The model checks the bound for each user with several seeds.
- Each new guard has a red control.
- `ruff check` and `mypy` pass.

No local run of these files on the last commit was done when this report was written. They are left to the CI, as the full suite is.

## Review

An independent reviewer read the change before the line. The verdict was NEEDS_REVISION with four major findings. No finding was a wrong delete. The line answers three of them, and a new test answers the fourth. The pull request holds the verdict for the last commit.

Revision cycles: 1

Reflection rows written: 1

## Known limits

- One process keeps the line. A restart starts a new one.
- A turn of a user can pass the time limit of the sweep until it deletes its first row. The statement timeout bounds each statement.
- The sweep makes about 44 statements for each user. Issue 244 covers this and an earlier start of the next sweep.
- Nobody measured a host without other load.
