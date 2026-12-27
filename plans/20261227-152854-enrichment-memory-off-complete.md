## Plan Complete: Stop enrichment for users with memory off

The enrichment worker no longer sends the stored text of a user whose memory is off. The selections leave those rows out. A send scope reads the state again before each embedder request.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/287
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/288

**Phases Completed:** 1 of 1
1. Phase 1: Filter the selections and gate the sends

**All Files Created/Modified:**
- `memory/memtrunk_memory/repositories/enrichment_backlog.py`
- `memory/memtrunk_memory/repositories/session_memory.py`
- `memory/memtrunk_memory/repositories/stats.py`
- `memory/memtrunk_memory/ingestion/enrichment.py`
- `memory/memtrunk_memory/ingestion/enrichment_backlog_cache.py`
- `memory/memtrunk_memory/ingestion/job_send_scope.py`
- `memory/memtrunk_memory/ingestion/backlog_cursor.py`
- `memory/tests/test_enrichment_memory_off.py` (new)
- `memory/tests/test_model_send_census.py`
- `memory/tests/model_send_census_support.py`
- `memory/README.md`
- `CHANGELOG.md`

**Key Functions Added:**
- `owner_memory_conditions`, `off_user_ids`, `org_versions`
- `require_owners_memory`, `owner_send_scope`, `zero_when_refused`

**Decisions and assumptions**
- "Memory off" means org off, org inactive, user disabled, admin off and self off. A Deep memory forbid alone does not count.
- With auth off, the worker behaves as before.
- The turns of an off user wait in the inbox. The retention sweep still deletes them by age.
- The older changelog entry for issue 227 keeps its text. The new entry says that it closes that gap.

**Test Coverage:**
- Run in `memory/` with `MEMTRUNK_MEMORY_EXTENSIONS=off`:
    - `python -m pytest -p no:cacheprovider -q -n 2 --dist=worksteal <selected files, first part>`: 1556 passed, 255 skipped, exit 0.
    - The same command with the second part: 1537 passed, 217 skipped, exit 0.
    - `python -m pytest -p no:cacheprovider -q tests/test_enrichment_memory_off.py tests/test_model_send_census.py`: 116 passed, exit 0.
    - `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`: exit 0.
    - `python -m mypy memtrunk_memory ../memtrunk_launcher`: exit 0.
- Run in `embedder/`: `python -m pytest -p no:cacheprovider -q tests/test_public_surface_hygiene.py`: 31 passed, exit 0.
- The implementation and the reviews ran red controls. Each removed guard made a test fail.
- The new off-user tests ran on SQLite only. The `memory-postgres` job does not list them.
- Left to CI: the full suites (jobs `memory`, `memory-postgres`, `embedder`, the wheel jobs and the benchmark jobs).

Test gate: targeted (128 tests), full suite left to the MR pipeline

Reason: the project declares `Test gate: targeted` and a CI pipeline.

The selector returned exit 1 for `memory/memtrunk_memory/repositories/enrichment_backlog.py`. The job `memory` covers it. `.github/workflows/ci.yml` line 4 is `pull_request:` with no path filter. Line 16 is `memory:`. Line 62 is `python -m pytest -n "${PYTEST_WORKERS:-auto}" --dist=worksteal -p no:cacheprovider -q`.

Chosen test files in `memory/tests/`:

`test_agent_recall_durable_rule.py`, `test_agent_recall_edges.py`, `test_agent_report_selection_db.py`, `test_agent_report_selector_e2e.py`, `test_agent_report_stamp_timeout.py`, `test_agent_report_tick_paging.py`, `test_awaiting_consolidation_view.py`, `test_calls_outside_transactions_pg.py`, `test_consolidation_statement_timeout_pg.py`, `test_dedup_sweep_reads_pg.py`, `test_dense_scope_sql.py`, `test_dense_search_gucs_pg.py`, `test_dense_search_sql.py`, `test_derived_claim_scrub.py`, `test_derived_row_scrub.py`, `test_derived_stage_scrub.py`, `test_digest_client_turns.py`, `test_digest_runs.py`, `test_digest_split_cap_wait.py`, `test_doc_hash_scoped_read.py`, `test_early_sweep.py`, `test_embed_worker_state.py`, `test_enqueue_scan.py`, `test_enrichment_backlog_cache.py`, `test_enrichment_backlog_cursor.py`, `test_enrichment_backlog_cursor_races.py`, `test_enrichment_backlog_eligibility.py`, `test_enrichment_memory_off.py`, `test_enrichment_retention_skip.py`, `test_entity_browse_paging.py`, `test_entity_delete_relations.py`, `test_entity_orphan_cleanup.py`, `test_entity_subgraph.py`, `test_erase_during_model_call.py`, `test_erase_of_a_shown_fact.py`, `test_erase_of_loose_turns.py`, `test_erase_of_waiting_turns.py`, `test_extension_selection_seam.py`, `test_failed_digest_spend.py`, `test_held_digest_mining.py`, `test_hidden_row_counts_pg.py`, `test_hidden_row_recall_legs_pg.py`, `test_hidden_row_recall_pool.py`, `test_ingest_plan.py`, `test_injection_pack_order.py`, `test_keep_place_retention.py`, `test_knob_default_profile.py`, `test_ledger_erase_guards.py`, `test_local_capture_to_recall.py`, `test_local_consolidation.py`, `test_lookahead_early_call.py`, `test_memory_access_write_daily.py`, `test_memory_archive_batch.py`, `test_memory_archive_pg.py`, `test_memory_archive_sweep.py`, `test_memory_custom_plan.py`, `test_memory_custom_plan_pg.py`, `test_memory_dedup_adjudicator.py`, `test_memory_dedup_sweep_cursor.py`, `test_memory_dedup_sweep_read_forms.py`, `test_memory_dedup_sweep_report_reads.py`, `test_memory_enrichment_agent_id.py`, `test_memory_enrichment_cascade_scan.py`, `test_memory_enrichment_lane_lookback.py`, `test_memory_enrichment_priority_lane.py`, `test_memory_inblock_dedup_injection.py`, `test_memory_min_content_chars.py`, `test_memory_outcome_instrument_v2.py`, `test_memory_recall_suppression.py`, `test_memory_recall_timing.py`, `test_memory_recall_user_id_widening.py`, `test_memory_retention_batches.py`, `test_memory_retention_hold.py`, `test_memory_retention_pg.py`, `test_memory_retention_sweep_digest_gate.py`, `test_memory_targeted_semantic_reads.py`, `test_memory_temporal.py`, `test_memory_update_path_locks.py`, `test_migration_0017_unconsumed_digest_index.py`, `test_migration_0020_overview_count_indexes.py`, `test_migration_0023_hidden_row_marker_index.py`, `test_migration_c9e4a7b2d158_latest_semantic_text_md5_index.py`, `test_migration_c9e4a7b2d158_latest_semantic_text_md5_index_pg.py`, `test_migration_revisions_pg.py`, `test_model_send_census.py`, `test_nearest_semantic_facts_pg.py`, `test_overview_backlog_counts.py`, `test_own_and_shared_rows.py`, `test_parked_expiry.py`, `test_parked_expiry_bound.py`, `test_parked_expiry_budgets.py`, `test_parked_expiry_line.py`, `test_parked_expiry_order.py`, `test_parked_expiry_projects.py`, `test_public_qa_consolidation.py`, `test_recall_agent_scoped_readmit.py`, `test_recall_candidate_capture.py`, `test_recall_entity_tools.py`, `test_recall_injection_floor.py`, `test_recall_leg_bounds.py`, `test_recall_loop_scope.py`, `test_recall_timing_line.py`, `test_restated_facts.py`, `test_restated_writers.py`, `test_retention_skip_hold.py`, `test_same_session_known_facts.py`, `test_send_gate_stages.py`, `test_session_erasure_lineage.py`, `test_session_memory_archive_erasure.py`, `test_session_memory_reader_census.py`, `test_sqlite_lexical_search.py`, `test_sqlite_vector_scan.py`, `test_sqlite_vector_storage.py`, `test_stored_place_erase.py`, `test_stored_place_rules.py`, `test_stored_place_visibility.py`, `test_stored_place_writes.py`, `test_subagent_hidden_row_isolation.py`, `test_subagent_hidden_rows.py`, `test_subagent_hidden_rows_pg.py`, `test_subagent_turn_facts.py`, `test_subagent_turn_facts_backfill.py`, `test_subagent_turn_facts_backfill_pg.py`, `test_subagent_turn_facts_hook.py`, `test_subagent_turn_facts_pg.py`, `test_subagent_turn_facts_purge.py`, `test_sweep_scopes.py`, `test_unenriched_archive.py`

**Reviews**
- The phase review: APPROVED.
- The final whole-task review: APPROVED.

Revision cycles: 0

Reflection rows written: 0

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Direct remember path sends the text of an off user | bug | MEDIUM | guarded | `memory/memtrunk_memory/ingestion/direct_ingest.py:296` | ghcp-dedupe-27347cb2bce9 | https://github.com/pythonlessons/memtrunk/issues/290 |
| A delete of the principal row releases the waiting turns | bug | MEDIUM | guarded | `memory/memtrunk_memory/repositories/principals.py:171` | ghcp-dedupe-68d659e637c8 | https://github.com/pythonlessons/memtrunk/issues/291 |
| The backlog counts did not leave out off users | bug | LOW | agent-ok | `memory/memtrunk_memory/repositories/stats.py:241` | `memory/memtrunk_memory/repositories/stats.py` | fixed in this run |
| A refused send logs a "batched embed failed" warning | debt | LOW | agent-ok | `memory/memtrunk_memory/clients/embedder_client.py:405` | `memory/memtrunk_memory/clients/embedder_client.py` | not filed: low risk |
| `quarantined` can exceed `nullEmbedding` for a row with a vector of an older model | debt | LOW | agent-ok | `memory/memtrunk_memory/repositories/stats.py:241` | `memory/memtrunk_memory/repositories/stats.py` | not filed: low risk |
| The PostgreSQL job does not run the new off-user tests | debt | LOW | guarded | `.github/workflows/ci.yml:122` | `.github/workflows/ci.yml` | not filed: low risk |
| The PostgreSQL plan of the changed queries was not measured | debt | LOW | agent-ok | `memory/memtrunk_memory/repositories/enrichment_backlog.py:194` | `memory/memtrunk_memory/repositories/enrichment_backlog.py` | not filed: low risk |

**Lesson candidates (not written to the lessons file in an unattended run)**
- `upsert_org` does not change the principal versions of its members. A cursor that depends on memory state must also read the org rows.
- `hard_off_user_ids` and `user_send_scope` include the admin Deep forbid. `hard_off_exists` does not. Base memory jobs need the second predicate.

**Skill candidate:** none.

**Left on the machine:** the task worktree stays until the pull request is merged.
