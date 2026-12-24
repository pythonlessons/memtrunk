# Completion report: prompts show facts of the same session only

**Plan:** `20261223-214519-same-session-known-facts-plan.md`
**Issue:** https://github.com/pythonlessons/memtrunk/issues/110
**Branch:** fix/same-session-known-facts
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/132
**Test gate:** targeted. The full suite is left to the CI of the pull request. CI had no result when this report was written.

## Result

- The prompts of the digest, the report facts and the turn facts show stored facts of the same session only.
- A claim of another session that repeats a stored fact becomes its own closed row, with its own wording and source. It has the tier `restated`.
- An erase hands a removed fact to the oldest restatement of each project. It keeps no wording of the erased session.
- The duplicate sweep and the project deletes follow the same rule.
- No migration, no new setting and no extra delete.

## Conditions of the owner

| Condition | Result | Tests |
|---|---|---|
| Other delete paths | Both project deletes hand facts over. Retention, the hidden row purge, decay and the user purge need no change | `test_a_project_delete_hands_over_to_another_project`, `test_a_purge_that_stops_part_way_leaves_nothing_on_the_next_run` |
| A correction stays | A closed fact stays closed after the handover | `test_a_handover_keeps_a_corrected_fact_closed` on both databases |
| Scope | A row keeps its user and project | `test_a_handover_never_reaches_another_user`, `test_the_oldest_restatement_of_each_project_takes_over` on both databases |
| Search data | Each search finds the promoted row | `test_each_search_finds_the_promoted_row`, `test_no_search_finds_a_restatement` on both databases |
| Growth | 3980 more rows and 9 MB for 200 sessions that state the same 20 facts | `test_lists_and_counts_leave_restatements_out` |
| Shared graph relations | Not changed | Issue 122 |

## Search data of a promoted row

- The row keeps the vector that it got when it was stored. The re-embed pass also covers rows with the tier `restated`.
- The chunk backfill skips a restatement and selects the row after its promotion.
- The handover writes the concept rows.
- The full-text index covers the row from the start.
- A fact of a digest has no entity mentions, so the handover writes none. The mentions of a fact that a person stored directly go with that fact.

## Evidence

- `test_restated_facts.py`: 62 passed. `test_restated_writers.py`: 28 passed. `test_restated_sweep.py`: 7 passed.
- `test_same_session_known_facts.py`: 39 passed.
- PostgreSQL: `test_dedup_sweep_reads_pg.py` 48 passed, `test_nearest_semantic_facts_pg.py` 42 passed, `test_memory_retention_pg.py` 57 passed.
- `test_erase_during_model_call.py`: 123 passed. `test_erase_of_a_shown_fact.py`: 65 passed.
- With the package code from before the change, 65 of the first 77 new SQLite tests fail.
- Each guard of the erase and the prompt filter has a mutant that makes a test fail.
- `ruff check` and `mypy` pass.
- The offline smoke runs of both benchmarks give the same answers before and after the change. There was no paid run.

## Review

Two independent reviews by agents that did not write the code. The last verdict is APPROVED.

Revision cycles: 2

## Known limits

- Rows that exist today do not change. A fact that already has sources of two sessions still makes an erase refuse.
- A correction across sessions depends on the duplicate check. `test_a_correction_across_sessions_depends_on_the_duplicate_check` covers the path and the loss.
- The two stages that mine old digests can still store a fact with sources of several sessions.
- On PostgreSQL, an erase of 20 restated facts took 0.7 seconds and of 300 took 3 seconds. Thousands of restated facts take much longer. Issue 131 covers it.
- An erase can end with a PostgreSQL deadlock while several writers fold facts. A second try works. Issue 134 covers it.
- The search time on PostgreSQL with many restatements was not measured.

## Follow-ups

- Issue 122: a graph relation that two sessions share.
- Issue 123: the consolidation lookahead with known facts on.
- Issue 131: the time of a large erase on PostgreSQL.
- Issue 134: a deadlock of an erase with several writers.
- The release that ships this change needs an entry with a new epoch in `WRITE_PATH_EPOCHS`.
