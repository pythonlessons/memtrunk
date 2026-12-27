## Plan Complete: Release only the claims of one consolidation run

A background consolidation run now claims jobs under its own owner. The release at the end of the run frees only that owner. A tick beside it in the same process keeps its claim.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/271
**PR:** https://github.com/pythonlessons/memtrunk/pull/272

**Phases Completed:** 1 of 1
1. Phase 1: Give each release scope its own claim owner

**All Files Created/Modified:**
- `memory/memtrunk_memory/ingestion/item_progress.py`
- `memory/memtrunk_memory/ingestion/consolidation.py`
- `memory/memtrunk_memory/hooks_cli.py`
- `memory/memtrunk_memory/shared/models.py` (comments only)
- `memory/memtrunk_memory/repositories/consolidation_jobs.py` (one comment)
- `memory/memtrunk_memory/repositories/consolidation_progress.py` (one docstring)
- `memory/tests/test_claim_run.py` (new)
- `memory/tests/test_claim_lease_races.py`
- `memory/tests/test_claim_owner.py`
- `CHANGELOG.md`

**Key Functions/Classes Added:**
- `claim_owner` and `claim_run` in `item_progress`.
- `release_own_claims` is removed from `consolidation`.

**Reviews**
- Phase review: APPROVED. It gave two minor points, and both are fixed.
- Final review: APPROVED. It gave one minor point, listed below.

**Evidence for the `Fixed` entry**
- The new test ran with the `origin/develop` sources. The `tick` and `wait` cases failed at `test_claim_run.py:100` with `('pending', None, None) == ('claimed', ...)`.
- `git show origin/develop:memory/memtrunk_memory/ingestion/consolidation.py` shows that `release_own_claims` released `_INSTANCE_TAG`.

**Test Coverage:**
- Run in `memory/`: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -n 2 --dist=worksteal -p no:cacheprovider -q <selected files>`, in five parts. 6451 passed, 565 skipped, exit 0.
- One earlier part hit the time limit of the call (exit 124). It gave no result. Its files ran again in two halves.
- `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`: exit 0.
- `python -m mypy memtrunk_memory ../memtrunk_launcher`: exit 0.
- In `embedder/`: `python -m pytest -q tests/test_public_surface_hygiene.py`: 31 passed, exit 0.
- Left to CI: the full `memory` suite, the `memory-postgres` job and the other jobs of `ci.yml`.

Test gate: targeted (232 tests), full suite left to the MR pipeline

- Reason: `CLAUDE.md` declares `Test gate: targeted` and a CI pipeline.
- The selector exit code was 1. `consolidation_progress.py` had no selected test. It has a docstring change only.
- CI job for that path: job `memory` in `.github/workflows/ci.yml`, which runs on `pull_request`. Its step `Tests (SQLite)` runs `python -m pytest -n "${PYTEST_WORKERS:-auto}" --dist=worksteal -p no:cacheprovider -q`. The final review checked this quote.

Revision cycles: 0

Reflection rows written: 0

**Lessons and skills**
- This run writes no lesson and no skill, because it is unattended.
- Candidate lesson: a change to `shared/models.py` makes the selector choose most of `memory/tests`. With 2 processes, plan several foreground parts.
- No skill candidate.

**Kept on the machine**
- The task worktree stays until the merge. After a merge, the sweep removes it.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A cancelled `memory_consolidate` tick leaves its claims until the lease ends | debt | LOW | agent-ok | `memory/memtrunk_memory/hooks_cli.py:819` | `memory/memtrunk_memory/hooks_cli.py` | not filed: low risk |
| Admin views show a longer `claimedBy` value for a background run | debt | LOW | agent-ok | `memory/memtrunk_memory/repositories/consolidation_views.py:74` | `memory/memtrunk_memory/repositories/consolidation_views.py` | not filed: low risk |

**Selected test files** (all in `memory/tests/`)

test_advisory_lock_pg test_agent_recall_durable_rule test_agent_recall_edges 
test_agent_report_facts test_agent_report_facts_budget_order test_agent_report_selection_db 
test_agent_report_selector_e2e test_agent_report_stamp_timeout test_archive_export 
test_attempt_fence test_attempt_guard test_benchmark_empty_store test_calls_outside_transactions 
test_calls_outside_transactions_pg test_cancelled_discard_charge test_candidate_scorer_seam 
test_capture_cross_path_dedupe test_capture_cross_path_dedupe_pg test_claim_lease_races 
test_claim_owner test_claim_run test_consolidation_lookahead 
test_consolidation_statement_timeout_pg test_content_settings_erase 
test_data_migration_covers_the_source_schema test_data_migration_target_only_columns 
test_data_migration_vectors test_dead_revive test_dedup_sweep_reads_pg test_deep_scope_answers 
test_dense_search_gucs_pg test_derived_claim_scrub test_derived_row_scrub test_derived_stage_scrub 
test_digest_chunk_coverage test_digest_client_turns test_digest_content_scrub test_digest_queue_pg 
test_digest_runs test_digest_spend_accumulator test_digest_split_cap test_digest_split_cap_wait 
test_digest_split_worker test_digest_summarizer_tail test_direct_ingest_shape_scrub 
test_doc_hash_scoped_read test_embedder_health_release test_enqueue_scan 
test_enrichment_backlog_cache test_enrichment_backlog_cursor test_enrichment_backlog_cursor_races 
test_enrichment_backlog_eligibility test_enrichment_retention_skip test_entity_browse_paging 
test_entity_delete_relations test_entity_orphan_cleanup test_entity_prune test_entity_subgraph 
test_entity_values test_erase_during_model_call test_erase_marks test_erase_of_a_shown_fact 
test_erase_of_loose_turns test_erasure_gaps test_extension_erase_contract 
test_extension_registration_and_erasure test_extension_selection_seam test_failed_digest_spend 
test_fallback_summarizer test_fts_terms test_gate_default_numbers test_held_digest_mining 
test_hidden_row_counts_pg test_home_paths test_hook_project_fold test_hooks_install_command_quoting 
test_hooks_install_data_dir test_hooks_install_remote test_hooks_single_source test_ingest_plan 
test_injection_max_row_chars test_injection_row_excerpt test_keep_place_retention 
test_knob_default_profile test_ledger_erase_forms test_ledger_erase_guards 
test_lifespan_spend_buffering test_linked_recall test_local_capture_to_recall 
test_local_consolidation test_local_embedder_cache test_local_engine_defaults 
test_local_recall_defaults test_local_selection test_local_service test_local_service_hooks 
test_local_service_launcher test_lookahead_early_call test_lookahead_known_facts test_mcp_and_hooks 
test_mcp_instructions test_mcp_selection test_memory_access_write_daily test_memory_admin_layers 
test_memory_archive_batch test_memory_archive_pg test_memory_archive_sweep test_memory_custom_plan 
test_memory_dedup_adjudicator test_memory_dedup_label_hook test_memory_dedup_label_purge 
test_memory_dedup_sweep_read_forms test_memory_dedup_sweep_report_reads 
test_memory_enrichment_agent_id test_memory_enrichment_cascade_scan 
test_memory_enrichment_lane_lookback test_memory_enrichment_priority_lane test_memory_events_emit 
test_memory_fact_quality test_memory_hard_off test_memory_inblock_dedup_injection 
test_memory_injection_query_erasure test_memory_injection_query_isolation 
test_memory_injection_query_repo test_memory_injection_signal_worker 
test_memory_outcome_instrument_v2 test_memory_purge_injection_signals 
test_memory_recall_query_capture test_memory_recall_stat test_memory_recall_user_id_widening 
test_memory_retention_batches test_memory_retention_hold test_memory_retention_pg 
test_memory_retention_sweep_digest_gate test_memory_status_fields 
test_memory_targeted_semantic_reads test_memory_update_path_locks test_migration_0013_inblock_dedup 
test_migration_0014_memory_dedup_label test_migration_0015_session_memory_archive 
test_migration_0016_injection_subagent_recall test_migration_0017_unconsumed_digest_index 
test_migration_0018_usefulness_extended_fields test_migration_0019_session_memory_agent_id 
test_migration_0021_drop_mention_entityid_index test_migration_0022_subagent_turn_fact_run 
test_migration_0023_hidden_row_marker_index test_migration_0024_recall_total 
test_migration_0026_consolidation_job_revive test_migration_0027_placed_project 
test_migration_nullability_matches_models test_migration_revisions_pg test_mining_spend 
test_nearest_semantic_facts_pg test_own_and_shared_rows test_own_rows_ledger test_pack_density 
test_parked_expiry test_parked_expiry_budgets test_parked_expiry_order test_parked_expiry_projects 
test_principal_and_purge_erasure test_project_pool_guards test_project_rotation test_project_runs 
test_project_runs_captured test_project_share_pg test_public_benchmarks 
test_public_qa_consolidation test_public_qa_hook test_public_qa_lookahead test_public_qa_near_match 
test_public_qa_preflight test_public_qa_reuse test_public_qa_selection test_public_qa_thinking 
test_public_retrieval_run test_recall_correlation_and_scope test_recall_entity_pages 
test_recall_entity_tools test_recall_injection_floor test_recall_limits test_recall_stat_health_pg 
test_recall_totals_persistence test_restated_facts test_restated_sweep test_restated_writers 
test_retention_skip_hold test_retention_skip_split test_reused_target_ids 
test_same_session_known_facts test_selection_bundled test_selection_keep_floor 
test_selection_package_data test_selection_scoring test_selection_wheel test_service_app 
test_service_auth test_session_erase_limits test_session_erasure_lineage 
test_session_memory_archive_erasure test_session_memory_archive_purge test_share_needs_organization 
test_shared_item_fields test_sqlite_create_lock test_sqlite_id_rebuild test_sqlite_schema_backfill 
test_sqlite_vector_storage test_stored_place_erase test_stored_place_rules 
test_stored_place_visibility test_stored_place_writes test_subagent_hidden_row_isolation 
test_subagent_hidden_rows test_subagent_hidden_rows_pg test_subagent_recall_mode 
test_subagent_turn_fact_run test_subagent_turn_fact_run_purge test_subagent_turn_facts 
test_subagent_turn_facts_backfill test_subagent_turn_facts_backfill_pg test_subagent_turn_facts_pg 
test_subagent_turn_facts_purge test_subagent_turn_facts_purge_pg test_summarizer_env 
test_summarizer_owner_scoped_key test_sweep_scopes test_unavailable_defer test_unenriched_archive 
test_unread_turns test_user_purge_sources test_user_summarizer_config_repo
