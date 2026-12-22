**Issue:** https://github.com/pythonlessons/memtrunk/issues/62

## Plan Complete: Remove entities that an erase leaves with no mention

A delete now removes an entity with no mention and no relation. A kept entity gets a `mentionCount` equal to its remaining mention rows. PR: https://github.com/pythonlessons/memtrunk/pull/87

**Phases Completed:** 1 of 1
1. Phase 1: reconcile entities on every mention delete

**What changed**
- `repositories/graph.py` has the shared delete and cleanup helpers and one PostgreSQL advisory lock.
- The session erase, the retention sweep, the knowledge path delete, the project delete, the null-project delete and the hidden row delete use the helpers.
- The digest writes its graph rows last, before the commit. This file was not in the first plan.

**All Files Created/Modified:**
- `memory/memtrunk_memory/repositories/graph.py`
- `memory/memtrunk_memory/repositories/session_memory.py`
- `memory/memtrunk_memory/repositories/session_erasure.py`
- `memory/memtrunk_memory/ingestion/consolidation.py`
- `memory/tests/test_entity_orphan_cleanup.py`
- `memory/tests/test_memory_retention_pg.py`
- `CHANGELOG.md`

**Review**
- The first phase review returned NEEDS_REVISION. The row locks could deadlock a delete with an entity writer. An advisory lock replaced them.
- The second phase review and the final whole-task review returned APPROVED with risk MEDIUM.
- After the final review, one commit joined two changelog headings and removed a repeated test fixture entry. The reviewer asked for both. The gates ran again.

**Verification**
- Targeted selection on the final merged tree, plus the two hygiene test files: 2048 passed, 166 skipped.
- CI PostgreSQL file list on a local container, before the last base sync: 186 passed. The last sync changed no file in `memory/`.
- `ruff check` and `mypy` passed.

**Limits**
- One lock key covers all users. A delete or a writer that waits past the statement timeout fails and rolls back.
- Only the session erase removes relations. The other deletes keep them, so the entities that they name stay.
- Unused rows from before this change stay.
- `admin/projects.py` and `ingestion/doc_sync.py` write after the graph cleanup. The `graph.py` docstring names both.

**Lesson candidate (not saved, unattended run)**
- A new database lock needs a lock-order table and a deadlock test with reversed order.
- The repository has no knowledge base folder, so no registry update applies.

Test gate: targeted (82 tests), full suite left to the MR pipeline

Reason: `CLAUDE.md` declares `Test gate: targeted` and a CI pipeline. The chosen tests follow.

```text
tests/test_agent_report_facts.py
tests/test_agent_report_facts_budget_order.py
tests/test_agent_report_selection_db.py
tests/test_agent_report_selector_e2e.py
tests/test_agent_report_stamp_timeout.py
tests/test_agent_report_tick_paging.py
tests/test_consolidation_lookahead.py
tests/test_consolidation_statement_timeout_pg.py
tests/test_dedup_sweep_reads_pg.py
tests/test_dense_search_gucs_pg.py
tests/test_dense_search_sql.py
tests/test_digest_content_scrub.py
tests/test_doc_hash_scoped_read.py
tests/test_embed_worker_state.py
tests/test_enrichment_backlog_cache.py
tests/test_enrichment_backlog_eligibility.py
tests/test_entity_orphan_cleanup.py
tests/test_extension_registration_and_erasure.py
tests/test_extension_selection_seam.py
tests/test_hidden_row_recall_legs_pg.py
tests/test_hidden_row_recall_pool.py
tests/test_ingest_plan.py
tests/test_injection_pack_order.py
tests/test_knob_default_profile.py
tests/test_local_consolidation.py
tests/test_memory_archive_batch.py
tests/test_memory_archive_pg.py
tests/test_memory_archive_sweep.py
tests/test_memory_custom_plan.py
tests/test_memory_custom_plan_pg.py
tests/test_memory_dedup_adjudicator.py
tests/test_memory_dedup_label_hook.py
tests/test_memory_dedup_sweep_cursor.py
tests/test_memory_dedup_sweep_read_forms.py
tests/test_memory_dedup_sweep_report_reads.py
tests/test_memory_enrichment_cascade_scan.py
tests/test_memory_enrichment_lane_lookback.py
tests/test_memory_enrichment_priority_lane.py
tests/test_memory_fact_quality.py
tests/test_memory_inblock_dedup_injection.py
tests/test_memory_min_content_chars.py
tests/test_memory_outcome_instrument_v2.py
tests/test_memory_recall_suppression.py
tests/test_memory_recall_timing.py
tests/test_memory_recall_user_id_widening.py
tests/test_memory_retention_batches.py
tests/test_memory_retention_hold.py
tests/test_memory_retention_pg.py
tests/test_memory_targeted_semantic_reads.py
tests/test_memory_temporal.py
tests/test_memory_update_path_locks.py
tests/test_migration_0017_unconsumed_digest_index.py
tests/test_migration_0023_hidden_row_marker_index.py
tests/test_migration_c9e4a7b2d158_latest_semantic_text_md5_index.py
tests/test_migration_c9e4a7b2d158_latest_semantic_text_md5_index_pg.py
tests/test_migration_revisions_pg.py
tests/test_nearest_semantic_facts_pg.py
tests/test_public_qa_consolidation.py
tests/test_public_qa_lookahead.py
tests/test_public_qa_preflight.py
tests/test_public_qa_thinking.py
tests/test_recall_agent_scoped_readmit.py
tests/test_recall_candidate_capture.py
tests/test_recall_injection_floor.py
tests/test_recall_leg_bounds.py
tests/test_session_erasure_lineage.py
tests/test_session_memory_archive_erasure.py
tests/test_session_memory_reader_census.py
tests/test_sqlite_lexical_search.py
tests/test_sqlite_vector_scan.py
tests/test_sqlite_vector_storage.py
tests/test_subagent_hidden_row_isolation.py
tests/test_subagent_hidden_rows.py
tests/test_subagent_hidden_rows_pg.py
tests/test_subagent_turn_facts.py
tests/test_subagent_turn_facts_backfill.py
tests/test_subagent_turn_facts_backfill_pg.py
tests/test_subagent_turn_facts_hook.py
tests/test_subagent_turn_facts_pg.py
tests/test_subagent_turn_facts_purge.py
tests/test_unavailable_defer.py
tests/test_unenriched_archive.py
```

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Entity names stay after a project delete because digest relations remain | bug | MEDIUM | guarded | `memory/memtrunk_memory/repositories/session_memory.py:3341` | ghcp-dedupe-47e5dc7d1756 | https://github.com/pythonlessons/memtrunk/issues/88 |
| The entity graph lock can time out a delete or an entity writer | debt | MEDIUM | guarded | `memory/memtrunk_memory/repositories/graph.py:47` | ghcp-dedupe-271a5f1456d5 | https://github.com/pythonlessons/memtrunk/issues/89 |
| A kept entity can keep the name, type and timestamps of erased content | bug | LOW | guarded | `memory/memtrunk_memory/repositories/graph.py:59` | ghcp-dedupe-47eec429c630 | https://github.com/pythonlessons/memtrunk/issues/90 |
| Decide on a one-time cleanup of entity rows that are already unused | decision | MEDIUM | owner | `memory/memtrunk_memory/repositories/graph.py:258` | ghcp-dedupe-2dd0501254c8 | https://github.com/pythonlessons/memtrunk/issues/91 |
| Add tests for entity cleanup after retention and across hidden row chunks | debt | LOW | guarded | `memory/tests/test_entity_orphan_cleanup.py:1` | ghcp-dedupe-7835c76ce43a | https://github.com/pythonlessons/memtrunk/issues/92 |
| Framework gap: reviewer-rejection in skills/implementation-workflow/SKILL.md | debt | LOW | guarded | `skills/implementation-workflow/SKILL.md:1` | ghcp-dedupe-8fc951d5e9c5 | https://github.com/pythonlessons/ghcp-agent/issues/419 |
