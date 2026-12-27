## Plan Complete: Read the memory state before each model request of a job

A job now reads the memory state of the person directly before it sends a model request. A refusal holds for the rest of the job. The duplicate sweep refuses a person with memory off. A census test lists the functions that send stored text.

**Pull request:** https://github.com/pythonlessons/memtrunk/pull/286
**Issue:** https://github.com/pythonlessons/memtrunk/issues/227
**Branch:** fix/send-gate-memory-off

**Phases Completed:** 2 of 2
1. ✅ Phase 1: Send gate, transport checks and job scopes. APPROVED.
2. ✅ Phase 2: Duplicate sweep, sender census and docs. APPROVED after one revision.

The final review of the whole diff asked for one text fix. It is APPROVED after that fix.

**All Files Created/Modified:**
- `memory/memtrunk_memory/shared/send_gate.py` (new)
- `memory/memtrunk_memory/shared/extensions.py`
- `memory/memtrunk_memory/clients/embedder_router.py`
- `memory/memtrunk_memory/ingestion/job_send_scope.py` (new)
- `memory/memtrunk_memory/ingestion/dedup_sweep_spend.py` (new)
- `memory/memtrunk_memory/ingestion/dedup_sweep_labels.py` (new)
- `memory/memtrunk_memory/ingestion/dedup_sweep.py`
- `memory/memtrunk_memory/ingestion/summarizer.py`
- `memory/memtrunk_memory/ingestion/consolidation.py`
- `memory/memtrunk_memory/ingestion/consolidation_memory_gate.py`
- `memory/memtrunk_memory/ingestion/mining_spend.py`
- `memory/memtrunk_memory/ingestion/agent_report_facts.py`
- `memory/memtrunk_memory/ingestion/subagent_turn_facts.py`
- `memory/tests/send_gate_support.py`, `test_send_gate.py`, `test_send_gate_jobs.py`, `test_send_gate_stages.py`, `test_send_gate_dedup_sweep.py` (new)
- `memory/tests/test_model_send_census.py`, `model_send_census_support.py` (new)
- `memory/tests/test_failed_digest_spend.py`
- `memory/README.md`, `CHANGELOG.md`

**Key Functions/Classes Added:**
- `send_gate.scope`, `check`, `check_from_thread`, `raise_if_refused`
- `job_send_scope`, `memory_send_scope`, `user_send_scope`

**Assumptions:**
- The report stages are jobs that send stored text, so they are in scope.
- The enrichment worker is out of scope. The issue does not name it. It is filed as https://github.com/pythonlessons/memtrunk/issues/287.
- The gate uses the present job read. The duplicate sweep uses the user verdict.

**Behavior to know:**
- Inside a send scope, a synchronous call of the package's remote embedder or reranker client on the event loop is refused, also with memory on.
- Chunks that passed their read before memory went off can still leave together.
- Each model request of a job costs one more state read. Nobody measured that cost.

**Test Coverage:**
- New behavior cases cover each acceptance criterion of the issue. Each guard has a red control in the implementer and reviewer runs.
- Run: targeted tests on the final tree, in two halves, `python -m pytest -n 2 --dist=worksteal -p no:cacheprovider -q` in `memory/` with extensions off: 5746 passed and 257 skipped, exit 0; 1994 passed, exit 0.
- Run: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`: exit 0.
- Run: `python -m mypy memtrunk_memory ../memtrunk_launcher`: exit 0.
- Run: `python -m pytest -q tests/test_public_surface_hygiene.py` in `embedder/`: 31 passed, exit 0.
- Left to CI: the full suites and the PostgreSQL tests (jobs `memory`, `memory (PostgreSQL)` and `embedder`).

Test gate: targeted (129 tests), full suite left to the MR pipeline

The selector chose the tests from the changed paths against `develop`. The run added the send gate tests, the census test and the package self-contained test. The list is at the end of this report.

The selector found no test for `ingestion/dedup_sweep_labels.py`, `ingestion/dedup_sweep_spend.py` and `ingestion/job_send_scope.py`. The job `memory` in `.github/workflows/ci.yml` runs on each pull request and tests them: `python -m pytest -n "${PYTEST_WORKERS:-auto}" --dist=worksteal -p no:cacheprovider -q`. The final reviewer confirmed this line.

**Evidence for the Fixed entries** (on `develop` before this change, paths under `memory/memtrunk_memory/`):
- `ingestion/summarizer.py:1274` sends `await llm.complete(`, and the file has no memory read.
- `ingestion/consolidation.py` near line 1144 waits for the limiter and then calls `digest_session` with no read.
- `clients/embedder_router.py:67` posts with no read.
- `ingestion/ingest_plan.py:429` calls the adjudicator with no read.
- `ingestion/agent_report_facts.py:220` calls `plan_tiers` with no read.
- `ingestion/dedup_sweep.py:684` calls `adjudicate`, and the file has no memory read.

Revision cycles: 2

Reflection rows written: 2

**Candidates for later (unattended run, not written to the lesson files):**
- Lesson: for a rule that forbids a send, list each extension callback and its callers, not only the client methods.
- Skill: none.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Stop enrichment from sending the stored turns of a user with memory off | bug | MEDIUM | guarded | `memory/memtrunk_memory/ingestion/enrichment.py:644` | ghcp-dedupe-38f08c58e5d5 | https://github.com/pythonlessons/memtrunk/issues/287 |
| The `inblock_dropped` hook of a live recall gets recall rows with no new state read | debt | LOW | guarded | `memory/memtrunk_memory/injection/recall_injection.py:1145` | `memory/memtrunk_memory/injection/recall_injection.py` | not filed: low risk |
| The census does not watch `apply_ingest_plan` | debt | LOW | agent-ok | `memory/tests/test_model_send_census.py:1` | `memory/tests/test_model_send_census.py` | not filed: low risk |
| No test covers a refused label request in the digest job | debt | LOW | agent-ok | `memory/memtrunk_memory/ingestion/consolidation.py:1302` | `memory/memtrunk_memory/ingestion/consolidation.py` | not filed: low risk |
| A hook that breaks the send contract gives a stop reason and can cost a second run | debt | LOW | guarded | `memory/memtrunk_memory/ingestion/dedup_sweep.py:131` | `memory/memtrunk_memory/ingestion/dedup_sweep.py` | not filed: low risk |
| A switch between the consent read and a paid report call can use the attempt with no result | debt | LOW | guarded | `memory/memtrunk_memory/ingestion/agent_report_facts.py:167` | `memory/memtrunk_memory/ingestion/agent_report_facts.py` | not filed: low risk |
| One long sentence in the changelog entry | doc | LOW | agent-ok | `CHANGELOG.md:110` | `CHANGELOG.md` | not filed: low risk |
| Reflection row: a callback that can send was on no list | debt | LOW | guarded | `.claude/skills/implementation-workflow/SKILL.md:1` | `.claude/skills/implementation-workflow/SKILL.md` | not filed: low risk |
| Reflection row: a changelog sentence was added without a code trace | debt | LOW | guarded | `.claude/agents/atlas.md:1` | `.claude/agents/atlas.md` | not filed: low risk |

**Left on the machine on purpose:**
- The two reflection rows stay in the local queue file.
- The untracked plan file that the primary checkout held before this run stays as it was.

**Chosen test files** (under `memory/`):

test_adjudicator_charge_cancel.py test_agent_report_facts.py test_agent_report_facts_budget_order.py test_agent_report_stamp_timeout.py test_attempt_guard.py test_awaiting_consolidation_view.py test_calls_outside_transactions.py test_cancelled_discard_charge.py test_claim_lease_races.py test_claim_owner.py test_claim_run.py test_consolidation_lookahead.py test_consolidation_statement_timeout_pg.py test_dead_revive.py test_dedup_sweep_reads_pg.py test_deep_scope_answers.py test_dense_search_gucs_pg.py test_derived_claim_scrub.py test_derived_row_scrub.py test_derived_stage_scrub.py test_digest_chunk_coverage.py test_digest_content_scrub.py test_digest_provenance.py test_digest_runs.py test_digest_split.py test_digest_split_cap.py test_digest_split_cap_wait.py test_digest_split_check.py test_digest_split_worker.py test_digest_summarizer_tail.py test_embedder_probe_answer.py test_embedder_reset.py test_enqueue_scan.py test_entity_delete_relations.py test_entity_orphan_cleanup.py test_erase_during_model_call.py test_erase_of_a_shown_fact.py test_erasure_gaps.py test_extension_erase_contract.py test_extension_registration_and_erasure.py test_extension_selection_seam.py test_failed_digest_spend.py test_fallback_summarizer.py test_gateway_url.py test_healthz_selection.py test_healthz_selection_status.py test_held_digest_mining.py test_hidden_row_recall_pool.py test_ingest_plan.py test_injection_pack_order.py test_keep_place_retention.py test_knob_default_profile.py test_ledger_erase_guards.py test_linked_deep.py test_linked_sets.py test_local_consolidation.py test_local_selection.py test_lookahead_early_call.py test_lookahead_known_facts.py test_mcp_selection.py test_memory_access_write_daily.py test_memory_admin_dispatch.py test_memory_admin_layers.py test_memory_archive_batch.py test_memory_archive_pg.py test_memory_archive_sweep.py test_memory_dedup_adjudicator.py test_memory_dedup_label_hook.py test_memory_dedup_label_purge.py test_memory_dedup_sweep_cursor.py test_memory_dedup_sweep_read_forms.py test_memory_dedup_sweep_seed_timeout.py test_memory_dedup_verdict_fields.py test_memory_digest_pitfall.py test_memory_fact_quality.py test_memory_hard_off.py test_memory_inblock_dedup_injection.py test_memory_recall_query_capture.py test_memory_retention_batches.py test_memory_retention_hold.py test_memory_retention_pg.py test_memory_status_fields.py test_memory_targeted_semantic_reads.py test_mining_spend.py test_model_send_census.py test_model_unserved_marker.py test_package_self_contained.py test_parked_expiry.py test_principal_and_purge_erasure.py test_project_pool_guards.py test_project_rotation.py test_project_runs.py test_project_runs_captured.py test_public_qa_arms.py test_public_qa_consolidation.py test_public_qa_lookahead.py test_public_qa_preflight.py test_public_qa_reuse_run.py test_public_qa_selection.py test_public_qa_thinking.py test_raw_summarizer_default_base_url.py test_recall_correlation_and_scope.py test_restated_facts.py test_restated_sweep.py test_restated_writers.py test_retention_skip_hold.py test_same_session_known_facts.py test_send_gate.py test_send_gate_dedup_sweep.py test_send_gate_jobs.py test_send_gate_stages.py test_session_erase_limits.py test_shared_item_fields.py test_stored_place_writes.py test_subagent_hidden_row_isolation.py test_subagent_turn_fact_run_purge.py test_subagent_turn_facts.py test_subagent_turn_facts_backfill.py test_subagent_turn_facts_pg.py test_subagent_turn_filter.py test_summarizer_accept_truncated.py test_summarizer_call_log.py test_summarizer_env.py test_summarizer_quota_classification.py test_summarizer_xml_blocks.py test_tagged_claims_time.py test_unavailable_defer.py test_upstream_status_marker.py test_user_purge_sources.py
