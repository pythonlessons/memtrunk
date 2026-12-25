# Completion report: the digest queue and the daily spend

**Plan:** `20261225-020500-queue-and-cost-plan.md`
**Branch:** fix/queue-and-cost
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/186

Test gate: targeted (the files below), full suite left to the CI of the pull request.

## Result

1. **Issue 153.** After a counted failure of one project, the next attempt takes another due open project of the session. A success of that project keeps the failures and the revives of the failing one. So the failing project still ends in the dead state.
2. **Issue 114.** Each fact call and each procedure call of the mining stage counts for the daily spend one time, also after a failure, a discard or a cancel. The stage starts no group for a user at a cap or with an unread spend.
3. **Issue 118.** A cancel during the charge of a discarded digest releases the job.

No migration and no new setting.

## Decisions

- The column `project` of a job names the project of the last counted failure while `attempts` is above 0. A release for a closed switch and the parked sweep keep that name.
- `deferrals` above 0 with no reason marks that the failing project goes next. Without this mark, a project that is due at each claim starves the failing one, and it never ends.
- A free retry after a paid call takes the failing project again. Else a success of another project resets the streak of the free retries, and the paid call repeats without an end.
- The mining stage runs both calls of one group before the next group starts. A group whose fact call was paid and stored makes its second call, also past a cap and with an unread spend. Without it, a digest loses its procedures for ever. A group whose fact call failed is checked against the caps again.
- Old digests at a cap wait with no limit of attempts. Before, the cap of the fallback summarizer stamped them with no facts.

## Evidence

Each finding has a test that failed before the fix.

| Files | Result |
|---|---|
| `test_mining_spend.py`, `test_project_rotation.py`, `test_cancelled_discard_charge.py`, `test_parked_expiry.py` | 110 passed, exit 0 |
| `test_project_runs.py`, `test_dead_revive.py` with the rotation tests, on an earlier commit | 83 passed, exit 0 |
| `test_failed_digest_spend.py` with the mining and cancel tests, on an earlier commit | 80 passed, exit 0 |
| `test_awaiting_consolidation_view.py` | 9 passed, exit 0 |
| `test_consolidation_statement_timeout_pg.py` on PostgreSQL | 11 passed, exit 0 |

- Each guard has a red control that makes a test fail. The reviewer ran 15 mutants of its own, and each one failed a test.
- The reviewer ran a random simulation of 11 seeds over the real queue functions, before the last revision. No turn was lost, no closed project was digested and no job stayed claimed.
- `ruff check` and `mypy` pass.

Left to CI: the full SQLite suite and the other PostgreSQL files.

## Review

An independent reviewer read the change two times. The first verdict was NEEDS_REVISION with three major findings. The second verdict is APPROVED.

Revision cycles: 1

Reflection rows written: 1

## Known limits

- A session has one failure count. A success of the project of the last failure resets it for all projects of the session.
- While a failing project alternates with a project that fills its window each time, a third, older project can wait until the job is dead.
- A dead job stops the digests of each project of its session.
- The bound of one group past a cap holds for each worker process.
- The cap check of the mining stage reads the spend of each user in the batch in each tick. One batch of 32 users with the extractive summarizer took about 290 statements. Users at a cap add more.
- During a deploy with two versions, an old worker can reset a count for that time.
- Nobody tested a real model, a killed process or two full worker processes.

## Follow-ups

| Title | Type | Risk | Evidence |
|---|---|---|---|
| A late cancel or error can free the claim of another worker | bug | LOW | `memory/memtrunk_memory/repositories/consolidation_jobs.py` (`release`, `fail`) |
| Old digests of a user with memory off fill the mining batch | bug | LOW | `memory/memtrunk_memory/ingestion/consolidation.py` (`_consolidate_and_mine`) |
