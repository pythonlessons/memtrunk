# Completion report: a cheaper enrichment tick

**Plan:** `20261223-191500-enrichment-bounds-plan.md`
**Branch:** feat/enrichment-bounds
**Risk:** MEDIUM in the plan. The last review treated the whole stack as HIGH.
Test gate: targeted, full suite left to the CI of the pull request

## Result

- `memoryEnrichmentRescanMinutes` (env `MEMORY_ENRICHMENT_RESCAN_MINUTES`) exists. The default of 0 searches the whole capture inbox on each tick. An idle tick then sends the same statements as before.
- With a value above 0, the worker remembers a turn id up to which nothing is left, and starts there.
- A tick that selects turns reads the recall switches once more before it uses the selection. A turn of a switched-off project that arrives during the selection is left out. This also acts with the default settings.
- The chunk backfill now honors `memoryEnrichmentThrottleMs`. This changes a default install: the backfill waits 200 ms after each memory that it splits. The setting promised this pause, and the backfill ignored it.
- `enrichment.py` and `session_memory.py` did not grow. The queries of the inbox have their own module.

## Decisions

- The cursor is an id and not a time, because an import can add a turn with an old date.
- The cursor stays behind the ids of the last five minutes. A transaction can commit a lower id late.
- A change of the content floor, of a project switch or of a user record clears the cursor. So does the rescan time, a restart, an error of the selection and a new data copy.
- The search for turns of live sessions does not use the cursor.
- There is no new pause setting, because `memoryEnrichmentThrottleMs` does the same work.
- There is no size limit for the chunk table in this change.

## Numbers

PostgreSQL 16 with 320,000 synthetic memories and 227,000 captured turns, 2 CPUs. Nothing was left to enrich. Each value is the median of 10 ticks after the first two. The host was busy, and the three versions ran in turns.

| Version | Selection of one idle tick | Database CPU for each tick |
|---|---|---|
| `develop` | 758 ms | 1,132 ms |
| This change, default | 769 and 1,348 ms | 1,280 and 2,148 ms |
| This change, rescan time of 60 minutes | 51 and 27 ms | 14 and 8 ms |

- With nothing to enrich, the default sends the same six statements as `develop`. The difference between these two rows is noise.
- One earlier round of `develop` ran next to other tests. It reached the statement limit of 5 s in most ticks and is not in the table.
- With the cursor, an idle tick sends 11 small statements, and 16 when the id moves. The first tick and each full search cost as much as before. After a restart, each tick searches the whole inbox for about five minutes.
- The test set the wait of five minutes to zero, so that the cursor could move at once.

## Evidence

- 66 SQLite files of the whole stack on `e0be7ca`: 4806 passed, 24 skipped, exit 0. They cover each changed test file, recall, sharing, isolation, erase, retention, the worker and the settings.
- 16 PostgreSQL files on `e0be7ca` passed on the test host, each with exit 0. `test_memory_retention_pg.py` had 57 passed and `test_project_share_pg.py` had 3 passed.
- Two PostgreSQL files did not pass on the test host, because it was overloaded. In `test_nearest_semantic_facts_pg.py`, 38 to 40 of 41 tests passed, and the others reached a time limit. `test_hidden_row_recall_legs_pg.py` did not finish its setup in the limit of 120 s. The CI of the pull request ran both on the same commit: 274 PostgreSQL tests passed and none was skipped.
- After that, the setup of the plan tests runs without the statement limit of the memory pool.
- `ruff` and `mypy` pass, and Alembic has one head.
- Each rule of the cursor and the second check of the switches has a test that fails without it.

## Reviews

Revision cycles: 1
Reflection rows written: 1

The first review found that a turn of a switched-off project could pass when it arrived during the selection with the cursor on. It also found two guards with no test. Both are fixed. The last commit of the fix applies the second check of the switches to the default path too.

A new reviewer then covered the whole stack of four changes on `e0be7ca`: the merges, the interaction of the changes, the SQL of the default tick on both databases, and the organization rule. The verdict was APPROVED. Its notes were about texts. The later commits hold these texts, the merge of `develop` and this report.

## Known limits

- After a restart, the id stays at 0 for about five minutes, so each tick searches the whole inbox.
- A turn that commits more than five minutes late can wait for the next full search.
- A turn whose memory row or archive row was deleted can become enrichable again. The worker sees it at the next full search.
- A data copy that fails leaves no record. Restart the service after it.
