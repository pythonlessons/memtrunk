# Completion report: background processing that recovers and respects each switch

**Plan:** `20261224-150000-digest-queue-recovery-plan.md`
**Branch:** feat/digest-queue-recovery

Test gate: targeted (the files below), full suite left to the CI of the pull request. CI had no result when this report was written.

## Result

1. **Bounded runs.** One digest run takes the oldest turns up to `consolidationMaxChunksPerRun` chunks. The rest goes back to the queue in the transaction that stores the digest. No turn is digested two times.
2. **Later chances for a dead job.** A dead job becomes claimable again after a delay that doubles, up to one day. It gets one attempt for each chance.
3. **Text of a client program.** Such a turn reaches no digest prompt, no source list and no roll-up. It stays stored, and retention can expire it.
4. **Linked projects.** A Deep memory switch that is off under one key of a repository holds for its linked keys and their subfolders. A setting that is at least as near as the linked folder wins. A linked key that is on turns nothing on.
5. **Parked turns.** A turn that waits behind a closed project switch expires by the normal retention rule. A turn that waits for any other reason stays.
6. **One run reads one project.** So each consent check of a run asks about the project of every turn in it. The linked rule holds with `AUTH_ENABLED` on and off.

## One project for each run

- The admission reads the unread turns of the session grouped by project, with no text. The run belongs to the first open project that is due, else to the open project with the oldest turn. It loads the turns of that project only.
- One pass over the session places the turns with no project. The run takes its turns by their ids. One placing statement reads at most 100 sessions.
- A turn with no project belongs to the project of the nearest earlier turn of its session that has one. It goes with the runs of that project. One with no such turn is never digested. The earlier turn can be read already, and a digest row counts too. A turn of a subagent places no other turn, because it can run in another project.
- The parked sweep deletes such turns before the turns that place them. A turn stays while a newer turn with no project belongs to its project through it.
- A session with unread turns outside the run is digested only when the turns of the run are idle or fill a window. This rule reads the unread turns and not the defer reason. So a session of one project behaves as before, also right after a switch opens.
- With no closed switch in the session, a run that waits is deferred with the neutral reason `cancelled`. So the gate health view does not count an open project as `gate_off`.
- The roll-up reads and replaces only the earlier digests of the project of the run.
- The parked sweep expires the turns of the oldest closed project of a session. Turns that belong to no project count as closed.
- With auth on, the sweep keeps each turn of a user with no mirror row.
- The window of a failing job loads more rows when turns that the digest does not read push it past the first load.
- An admission of a one-project session runs two more statements with auth on, the grouped read and the read of the ids. With auth off it runs three more, because it now reads the links. The count went from 4 to 7 in a local-mode test.

## Time of the reads

PostgreSQL 16 and SQLite on a busy host, with sessions of 20,000 unread turns. On PostgreSQL, another user had 50,000 rows in the table.

| Session | PostgreSQL grouped read | PostgreSQL load of a run | SQLite grouped read | SQLite load of a run |
|---|---|---|---|---|
| No project at all | 0.15 to 0.37 s | 0.09 to 0.12 s | 0.36 s | 0.33 s |
| A project on the first turn only | 0.12 to 0.19 s | 0.21 to 0.38 s | 0.30 s | 0.40 s |
| Mixed projects and no project | 0.13 to 0.17 s | 0.12 to 0.19 s | 0.30 s | 0.44 s |
| Each turn has a project | 0.13 to 0.26 s | 0.18 to 0.23 s | 0.37 s | 0.48 s |

The PostgreSQL ranges cover fresh and old table statistics. One session of 60,000 turns took 0.3 s for the grouped read and 1.0 s for the load of a run.

| Parked sweep on PostgreSQL | Time | Result |
|---|---|---|
| 20,000 jobs of 10 turns, nothing old | 0.05 to 0.15 s | 0 rows |
| 20,000 jobs, all old, with a project | 26 s | 100,000 rows, stops at its batch limit |
| 20,000 jobs, all old, no project | 26 s | 100,000 rows, stops at its batch limit |
| 20,000 jobs, all old, project on the first turn | 35 s | 100,000 rows, stops at its batch limit |
| 1 job of 20,000 old turns, no project | 4.0 to 5.5 s | 20,000 rows in 11 batches |
| 1 job of 20,000 old turns, project on the first turn | 4.5 to 7.5 s | 20,000 rows in 11 batches |

The one-job cases take 3.2 s on SQLite. The sweeps of this table ran with no time limit. A real sweep also stops at its time budget of 60 seconds. The host load was 20 to 35.

One statement places the turns of at most 100 sessions. The statement timeout is 5 s. By calculation, 100 parked sessions of about 4,000 turns each would reach it. Nobody measured that case.

## Settings

| Setting | Default | Bounds |
|---|---|---|
| `consolidationMaxChunksPerRun` | 12 | 0 to 100, 0 is no limit |
| `consolidationDeadReviveMax` | 5 | 0 to 50, 0 turns it off |
| `consolidationDeadReviveBackoffSec` | 3600 | 60 to 86400 |

## What a user can notice

- A session of more than 12 chunks gets several digests and not one.
- A session with turns of several projects gets one digest for each open project. Turns of a switched-off project in it are no longer digested.
- Dead jobs run again, also the jobs that were dead before the upgrade. This can cost model calls. The daily spend cap still holds.
- A user text that starts like a text of the client program is not digested.
- A project that is off under its git key is now off under each linked path too.
- **With a short retention window, turns of a project with Deep memory off are now deleted.** The default window is 36500 days, so a default install deletes nothing. A longer window or the archive action keeps the text.
- Turns with no project that no digest can read expire too.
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

- `consolidation_jobs.complete` has `remainder`, `fail` has `revive_backoff_sec` and `release` has `project`. A `release` without `project` keeps the stored project.
- `session_memory.get_working_turns` has `limit` and `only`, `get_standing_session_digests` has `project`, and `list_dead` has `revive_max`.
- The rows of `claim_batch` have the key `reviveCount`. The rows of `list_dead` have `reviveCount` and `nextReviveAt`.
- The private `agent_report._owner` returns three values, and `_explicit_deep` is gone.
- `summarizer_resolution.py` did not change.
- An extension that measures the usefulness of a digest now runs once for each run of a session.

## Evidence

- 123 SQLite test files that use a changed module or reach the worker: 7570 passed, 21 skipped.
- 8 PostgreSQL files: 241 passed. Three more files, for the turn facts and the duplicate sweep, passed on the commit before the last code change.
- A test compares each read with the rule in plain code, on random sessions.
- The PostgreSQL files run one project for each run and the linked rule through the queue, with auth on and off. They also run many waiting jobs when a switch opens.
- Each rule has a mutant that makes a test fail. One mutant survived on purpose: the status check of the revive, which only a database without row locks needs.
- `ruff check` and `mypy` pass.

Left to CI: the full suite.

## Known limits and what nobody tested

- No real model, no killed process and no two full worker processes. The PostgreSQL tests run two sessions.
- With the free retries of a stall or a lost connection, one chance can cost 3 to 6 calls.
- The local engine runs no retention sweep, so parked turns do not expire there.
- Two keys of one repository, such as a folder and its subfolder, count as two projects for a run.
- The place of a turn with no project comes from the stored turns and digests. An erase of a project removes both, so a later turn with no project then moves to the project before it. The expiry of read turns that gave no digest does the same. A turn that enrichment stores late can also change the place.
- A run with `consolidationMaxChunksPerRun` at 0 loads each turn of its project. For 20,000 turns this took up to 1.4 s on PostgreSQL.
- No PostgreSQL test guards the plan with old statistics. The growth test counts steps on SQLite.
- In a session of several closed projects, the later ones expire only after the oldest one has nothing left. With `active-days`, the oldest one can have no retention cutoff, and the later ones then stay.
- In a session of several open projects, a project whose digest always fails holds the others back until an admin requeues the job or the failure ends. No turn is lost.
- The gate health view can count a job as `gate_off` when only a turn with no project waits.
- A statement timeout in the read of the parked sessions stops the expiry of parked turns for that sweep.
- `consolidate --wait` digests nothing for a live session with turns outside the run, until the session is idle.
- During a deploy with two versions, an old worker that fails a revived job stores no time for the next chance. A new worker then revives it at once. The upgrade notes name this.
- A data copy between databases starts dead jobs at count 0.
- The backlog view of the admin pages still uses the old project rule. It can count a session that the worker now skips.

Revision cycles: 1

Reflection rows written: 1

## Follow-ups

| Title | Type | Risk | Evidence | Issue |
|---|---|---|---|---|
| The recall switch does not hold for linked projects | decision | MEDIUM | `memory/memtrunk_memory/injection/recall_injection.py`, `share_scope.py` | not filed: no issue writes from this session |
| The backlog view uses the old project rule | bug | LOW | `memory/memtrunk_memory/admin/reads.py` | not filed: no issue writes from this session |
| An erase of one project can move a later turn with no project to the project before it | bug | MEDIUM | `memory/memtrunk_memory/repositories/unread_turns.py` (`placed_turns`) | not filed: no issue writes from this session |
| The oldest closed project of a session holds back the expiry of the later ones | bug | LOW | `memory/memtrunk_memory/ingestion/parked_expiry.py` | not filed: no issue writes from this session |
| A project whose digest always fails holds back the other projects of its session | bug | LOW | `memory/memtrunk_memory/ingestion/project_run.py` | not filed: no issue writes from this session |
| One slow read stops the expiry of parked turns for all users | bug | LOW | `memory/memtrunk_memory/ingestion/parked_expiry.py` | not filed: no issue writes from this session |
| A retention window below the capture window can make a deleted row again | bug | MEDIUM | `memory/memtrunk_memory/repositories/session_memory.py` (`get_unenriched`) | not filed: no issue writes from this session |
| A private key header with no footer hides the text behind it | bug | LOW | `memory/memtrunk_memory/shared/text_scrub.py` | not filed: no issue writes from this session |
| Markdown forms such as `**Password:** value` stay visible | bug | LOW | `memory/memtrunk_memory/shared/text_scrub.py` | not filed: no issue writes from this session |
