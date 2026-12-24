# Completion report: background processing that recovers and respects each switch

**Plan:** `20261224-150000-digest-queue-recovery-plan.md`
**Branch:** feat/digest-queue-recovery. It is stacked on `fix/scrub-derived-rows`.

Test gate: targeted (the files below), full suite left to the CI of the pull request. CI had no result when this report was written.

## Result

1. **Bounded runs.** One digest run takes the oldest turns up to `consolidationMaxChunksPerRun` chunks. The rest goes back to the queue in the transaction that stores the digest. No turn is lost, and no turn is digested two times.
2. **Later chances for a dead job.** A dead job becomes claimable again after a delay that doubles, up to one day. It gets one attempt for each chance.
3. **Text of a client program.** Such a turn reaches no digest prompt, no source list and no roll-up. It stays stored, and retention can expire it.
4. **Linked projects.** A Deep memory switch that is off under one key of a repository holds for its linked keys and their subfolders. A setting that is at least as near as the linked folder wins. A linked key that is on turns nothing on.
5. **Parked turns.** A turn that waits behind a closed project switch expires by the normal retention rule. A turn that waits for any other reason stays.

## Settings

| Setting | Default | Bounds |
|---|---|---|
| `consolidationMaxChunksPerRun` | 12 | 0 to 100, 0 is no limit |
| `consolidationDeadReviveMax` | 5 | 0 to 50, 0 turns it off |
| `consolidationDeadReviveBackoffSec` | 3600 | 60 to 86400 |

## What a user can notice

- A session of more than 12 chunks gets several digests and not one.
- Dead jobs run again, also the jobs that were dead before the upgrade. This can cost model calls. The daily spend cap still holds.
- A user text that starts like a text of the client program is not digested.
- A project that is off under its git key is now off under each linked path too.
- **With a short retention window, turns of a project with Deep memory off are now deleted.** The default window is 36500 days, so a default install deletes nothing. A longer window or the archive action keeps the text.
- Turns with no project expire too, because no switch can ever digest them.
- The dead-letter view has the new fields `reviveCount` and `nextReviveAt`.

## Migration 0026

It adds three columns to `consolidation_job`. It rewrites no table and builds no index.

**The lock.** The kind is `ACCESS EXCLUSIVE` on `consolidation_job`. The table had 300,000 rows, on PostgreSQL 16 on a busy host.

| Statement | Wait for the lock | Lock held |
|---|---|---|
| Upgrade, no other work | 1 to 3 ms | 4 to 6 ms |
| Upgrade while claims repeat | 100 to 130 ms | 5 to 32 ms |
| Downgrade, no other work | 1 to 5 ms | 3 to 11 ms |
| Downgrade while claims repeat | 32 to 117 ms | 3 to 15 ms |

**The way back.** The version before this change works with the migrated database. This was tested:

- 11 PostgreSQL test files of the old code ran on copies of the migrated schema: 243 passed.
- A script with the old code ran capture, enrichment, recall, claim, digest with facts, a failure to dead, the dead-letter view, a requeue and a retention sweep. It ran on PostgreSQL and on SQLite, 11 of 11 steps on each.
- The old code finished or left each job state that the new code can leave behind.
- The old service started and answered `/healthz`.
- The old `db current` and `db upgrade` fail with `Can't locate revision identified by '0026_consolidation_job_revive'`. The Docker Compose stack runs `db upgrade` first, so the old stack does not start.
- The fix for that is a downgrade to `0025_facts_hnsw_index` with the new version. After it, the old `db upgrade` and the old service worked, and all jobs were still there. The upgrade notes hold the command.
- Nobody ran `docker compose` itself.

## For code that imports the package

No new argument is required, and each moved function still imports from its old module.

- `consolidation_jobs.complete` has `remainder`, `fail` has `revive_backoff_sec` and `release` has `project`.
- `session_memory.get_working_turns` has `limit`, and `list_dead` has `revive_max`.
- The rows of `claim_batch` have the key `reviveCount`. The rows of `list_dead` have `reviveCount` and `nextReviveAt`.
- The private `agent_report._owner` returns three values, and `_explicit_deep` is gone.
- `summarizer_resolution.py` did not change.

## Evidence

- 75 SQLite files that use a changed module: 7055 passed, 21 skipped.
- 8 PostgreSQL files: 227 passed.
- After the merge of the branch below: 353 passed in the new files of all three changes.
- Each rule has a mutant that makes a test fail. One mutant survived on purpose: the status check of the revive, which only a database without row locks needs.
- The parked part of a sweep over 20,000 parked jobs of 200 users takes 0.05 seconds when no turn is old. When all turns are old, one sweep deletes about 14,000 rows in 13 seconds and stops at its batch limit.
- `ruff check` and `mypy` pass.

Left to CI: the full suite.

## Known limits and what nobody tested

- No real model, no killed process and no two full worker processes. The PostgreSQL tests run two sessions.
- With the free retries of a stall or a lost connection, one chance can cost 3 to 6 calls.
- The local engine runs no retention sweep, so parked turns do not expire there.
- A data copy between databases starts dead jobs at count 0.
- The backlog view of the admin pages still uses the old project rule. It can count a session that the worker now skips.

Revision cycles: 0

Reflection rows written: 0

## Follow-ups

| Title | Type | Risk | Evidence | Issue |
|---|---|---|---|---|
| The recall switch does not hold for linked projects | decision | MEDIUM | `memory/memtrunk_memory/injection/recall_injection.py`, `share_scope.py` | not filed: no issue writes from this session |
| The backlog view uses the old project rule | bug | LOW | `memory/memtrunk_memory/admin/reads.py` | not filed: no issue writes from this session |
| A session with turns of two projects is gated by its oldest turn only | bug | MEDIUM | `memory/memtrunk_memory/ingestion/consolidation.py` | not filed: no issue writes from this session |
| A retention window below the capture window can make a deleted row again | bug | MEDIUM | `memory/memtrunk_memory/repositories/session_memory.py` (`get_unenriched`) | not filed: no issue writes from this session |
| A private key header with no footer hides the text behind it | bug | LOW | `memory/memtrunk_memory/shared/text_scrub.py` | not filed: no issue writes from this session |
| Markdown forms such as `**Password:** value` stay visible | bug | LOW | `memory/memtrunk_memory/shared/text_scrub.py` | not filed: no issue writes from this session |
