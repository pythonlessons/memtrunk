## Plan Complete: Keep waiting turns in place when a project is deleted

A public project delete no longer passes a turn with no project to an older project. Both public project deletes now take the erase lock and claim the waiting turns first, in the same transaction.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/259
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/299

**Phases Completed:** 1 of 1
1. Phase 1: Claim waiting turns before a project delete

**What changed**
- `session_memory_delete_by_project` claims the waiting turns before it deletes.
- `capture_inbox_delete_by_project` is now a wrapper that does the same steps. It had the same gap when a host called it first.
- A failed delete leaves no written project behind.
- The docs say how a host calls the two deletes.
- Three text points from an issue comment are correct now.

**Files**
- `memory/memtrunk_memory/_facade/erasure.py`
- `memory/tests/test_erase_of_loose_turns.py`
- `memory/memtrunk_memory/shared/platform/engine.py`
- `memory/README.md`
- `CHANGELOG.md`
- The completion report of the erase test connection change (one statement)

**Evidence for the Fixed changelog entry**
- `git show origin/develop:memory/memtrunk_memory/_facade/erasure.py` shows the fault. The memory delete only marks the user and calls the repository delete. The captured turn delete is a plain re-export.
- With that file, the new tests fail. The final reviewer ran this: 9 cases failed and 1 passed.

**Reviews**
- The phase review approved the code with minor documentation findings.
- The final review approved the whole diff with two wording findings.
- A reviewer checked the last wording fix and approved it.
- These are reviews of this run. They are not a review by a person.

**Test Coverage**
- New tests: behavior in both call orders, rollback of a failed delete, and lock order.
- Run on the final code, in `memory/` with `MEMTRUNK_MEMORY_EXTENSIONS=off`: `python -m pytest -n 2 --dist=worksteal -p no:cacheprovider -q <files>`, with the selected files in three parts.
    - Part 1: 1783 passed, 132 skipped, exit 0.
    - Part 2: 1218 passed, 125 skipped, exit 0.
    - Part 3: 2201 passed, 83 skipped, exit 0.
- `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`: passed, exit 0.
- `python -m mypy memtrunk_memory ../memtrunk_launcher`: no issues, exit 0.
- In `embedder/`, `python -m pytest -q tests/test_public_surface_hygiene.py`: 31 passed.
- Red controls on copies or temporary edits: no claim, no lock, lock after claim, no savepoint and no user mark each made a new test fail.
- Left to CI: the full suite and the PostgreSQL tests.

Test gate: targeted (180 tests), full suite left to the MR pipeline

The selector chose these test files, because they cover the changed package files.

Revision cycles: 0

Reflection rows written: 0

**Lesson candidate (not written to the lessons file)**
- A plan or report that names a file in the plan folder by path fails the public surface guard. Run the guard after the plan file is tracked.

**Skill candidate:** none.

**On the machine**
- After a merge, the run removes the task worktree and its test environment.
- If the pull request stays open, the worktree stays for follow-up work.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Docs do not say what one captured turn delete leaves | doc | LOW | agent-ok | `memory/README.md:689` | `memory/README.md` | fixed in this run |
| Label delete order can miss the labels of claimed turns | doc | LOW | agent-ok | `memory/memtrunk_memory/repositories/label_stat.py:105` | `memory/memtrunk_memory/repositories/label_stat.py` | fixed in this run |
| Docs do not say to call the deletes before other turn deletes | doc | LOW | agent-ok | `memory/README.md:689` | `memory/README.md` | fixed in this run |
| Deadlock text is too broad | doc | LOW | agent-ok | `memory/README.md:697` | `memory/README.md` | fixed in this run |
| Changelog entry does not say to call both deletes | doc | LOW | agent-ok | `CHANGELOG.md:111` | `CHANGELOG.md` | fixed in this run |
| A project delete with `project=None` can delete rows with no project (read only, not run) | debt | LOW | guarded | `memory/memtrunk_memory/repositories/session_memory.py:2763` | `memory/memtrunk_memory/repositories/session_memory.py` | not filed: low risk |
| No committed test covers the label order or one captured turn delete alone | debt | LOW | agent-ok | `memory/tests/test_erase_of_loose_turns.py:1` | `memory/tests/test_erase_of_loose_turns.py` | not filed: low risk |
| No PostgreSQL test runs a public delete against a concurrent writer | debt | LOW | agent-ok | `memory/memtrunk_memory/_facade/erasure.py:76` | `memory/memtrunk_memory/_facade/erasure.py` | not filed: low risk |

**Selected test files**
- test_advisory_lock_pg.py
- test_agent_recall.py
- test_agent_recall_candidates.py
- test_agent_recall_consent.py
- test_agent_recall_edges.py
- test_agent_recall_isolation.py
- test_agent_report_facts.py
- test_agent_reports_replay_consent.py
- test_archive_export.py
- test_awaiting_consolidation_view.py
- test_candidate_scorer_seam.py
- test_capture_cross_path_dedupe.py
- test_capture_cross_path_dedupe_pg.py
- test_consolidation_lookahead.py
- test_consolidation_statement_timeout_pg.py
- test_content_settings_erase.py
- test_deep_scope_answers.py
- test_dense_search_gucs_pg.py
- test_dense_search_sql.py
- test_derived_claim_scrub.py
- test_digest_chunk_coverage.py
- test_digest_content_scrub.py
- test_digest_summarizer_tail.py
- test_direct_ingest_shape_scrub.py
- test_direct_write_switch.py
- test_doc_hash_scoped_read.py
- test_embed_worker_state.py
- test_embedder_health_release.py
- test_enrichment_backlog_cache.py
- test_enrichment_backlog_cursor.py
- test_enrichment_backlog_cursor_races.py
- test_enrichment_backlog_eligibility.py
- test_enrichment_memory_off.py
- test_entity_browse_paging.py
- test_entity_delete_relations.py
- test_entity_orphan_cleanup.py
- test_entity_prune.py
- test_entity_subgraph.py
- test_entity_values.py
- test_erase_during_model_call.py
- test_erase_marks.py
- test_erase_of_loose_turns.py
- test_erase_of_waiting_turns.py
- test_erasure_gaps.py
- test_extension_erase_contract.py
- test_extension_registration_and_erasure.py
- test_extension_selection_seam.py
- test_failed_digest_spend.py
- test_fallback_summarizer.py
- test_gateway_url.py
- test_hidden_row_counts_pg.py
- test_hidden_row_recall_legs_pg.py
- test_hidden_row_recall_pool.py
- test_home_paths.py
- test_ingest_plan.py
- test_keep_place_retention.py
- test_ledger_erase_forms.py
- test_ledger_erase_guards.py
- test_lifespan_spend_buffering.py
- test_linked_recall.py
- test_live_sessions_content_settings.py
- test_local_capture_to_recall.py
- test_local_consolidation.py
- test_lookahead_early_call.py
- test_lookahead_known_facts.py
- test_mcp_and_hooks.py
- test_memory_access_write_daily.py
- test_memory_admin_layers.py
- test_memory_archive_batch.py
- test_memory_archive_pg.py
- test_memory_archive_sweep.py
- test_memory_custom_plan.py
- test_memory_dedup_adjudicator.py
- test_memory_dedup_label_hook.py
- test_memory_dedup_label_purge.py
- test_memory_dedup_sweep_cursor.py
- test_memory_dedup_sweep_read_forms.py
- test_memory_dedup_sweep_report_reads.py
- test_memory_dedup_verdict_fields.py
- test_memory_enrichment_agent_id.py
- test_memory_enrichment_cascade_scan.py
- test_memory_enrichment_lane_lookback.py
- test_memory_enrichment_priority_lane.py
- test_memory_events_emit.py
- test_memory_fact_quality.py
- test_memory_hard_off.py
- test_memory_inblock_dedup_injection.py
- test_memory_injection_query_erasure.py
- test_memory_injection_query_isolation.py
- test_memory_injection_query_repo.py
- test_memory_injection_signal_worker.py
- test_memory_min_content_chars.py
- test_memory_mmr.py
- test_memory_outcome_instrument_v2.py
- test_memory_project_share_repo.py
- test_memory_purge_injection_signals.py
- test_memory_recall_query_capture.py
- test_memory_recall_stat.py
- test_memory_recall_suppression.py
- test_memory_recall_timing.py
- test_memory_recall_user_id_widening.py
- test_memory_retention_batches.py
- test_memory_retention_hold.py
- test_memory_retention_sweep_digest_gate.py
- test_memory_status_fields.py
- test_memory_targeted_semantic_reads.py
- test_memory_temporal.py
- test_memory_update_path_locks.py
- test_merge_shards_partial.py
- test_migration_0017_unconsumed_digest_index.py
- test_migration_0020_overview_count_indexes.py
- test_migration_0023_hidden_row_marker_index.py
- test_migration_c9e4a7b2d158_latest_semantic_text_md5_index_pg.py
- test_nearest_semantic_facts_pg.py
- test_overview_backlog_counts.py
- test_own_and_shared_rows.py
- test_own_rows_ledger.py
- test_parked_expiry_failures.py
- test_principal_and_purge_erasure.py
- test_principal_delete_memory_off.py
- test_project_pool_guards.py
- test_project_pool_keys.py
- test_project_runs_captured.py
- test_project_share_pg.py
- test_public_qa_consolidation.py
- test_public_qa_controls.py
- test_public_qa_embedding_cache.py
- test_public_qa_lookahead.py
- test_public_qa_preflight.py
- test_public_qa_reuse_run.py
- test_public_qa_runner.py
- test_public_qa_shard_from_run.py
- test_public_qa_shards.py
- test_public_qa_thinking.py
- test_recall_agent_scoped_readmit.py
- test_recall_candidate_capture.py
- test_recall_correlation_and_scope.py
- test_recall_entity_pages.py
- test_recall_entity_tools.py
- test_recall_injection_floor.py
- test_recall_leg_bounds.py
- test_recall_limits.py
- test_recall_raw_turns_setting.py
- test_recall_timing_line.py
- test_recall_totals_persistence.py
- test_restated_facts.py
- test_saved_block_switch.py
- test_service_app.py
- test_service_auth.py
- test_session_erase_limits.py
- test_session_erasure_lineage.py
- test_session_memory_archive_erasure.py
- test_session_memory_archive_purge.py
- test_share_needs_organization.py
- test_share_scope.py
- test_shared_item_fields.py
- test_sqlite_lexical_search.py
- test_sqlite_vector_scan.py
- test_sqlite_vector_storage.py
- test_stored_place_visibility.py
- test_stored_place_writes.py
- test_subagent_hidden_row_isolation.py
- test_subagent_hidden_rows.py
- test_subagent_hidden_rows_pg.py
- test_subagent_recall_mode.py
- test_subagent_turn_fact_run.py
- test_subagent_turn_fact_run_purge.py
- test_subagent_turn_facts.py
- test_subagent_turn_facts_backfill.py
- test_subagent_turn_facts_backfill_pg.py
- test_subagent_turn_facts_pg.py
- test_subagent_turn_facts_purge.py
- test_subagent_turn_facts_purge_pg.py
- test_summarizer_chain_version.py
- test_summarizer_owner_scoped_key.py
- test_switch_and_own_rows.py
- test_unenriched_archive.py
- test_user_purge_sources.py
- test_user_summarizer_config_repo.py
- test_worker_singleton_lock.py
