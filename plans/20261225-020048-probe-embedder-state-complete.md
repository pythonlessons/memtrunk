## Plan Complete: Pass embedderState through the embedder health probe

The memory health probe now returns `embedderState`. A running model load delays the outage alert for a bounded number of checks.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/108
**PR:** https://github.com/pythonlessons/memtrunk/pull/157
**Branch:** fix/probe-embedder-state

**Phases Completed:** 1 of 1
1. Phase 1: Probe state and alert rule. Review: APPROVED.

The final whole-task review also ended APPROVED.

**Behavior**
- The probe result holds `embedderState`. The value is `None` for an older embedder, a failed request and no URL.
- A `loading` probe alerts only after `max(embedderHealthMinConsecutiveFailures, 10)` unhealthy checks in a row.
- A `failed` probe and a probe with no state alert at the knob value.
- A retry that runs reads `loading`, so it can delay the alert.
- The first load at embedder startup alerts as before.

**All Files Created/Modified:**
- `memory/memtrunk_memory/clients/embedder_client.py`
- `memory/memtrunk_memory/observability/embedder_health_alert.py`
- `memory/memtrunk_memory/service_workers.py`
- `memory/tests/test_embedder_health_load_state.py`
- `CHANGELOG.md`
- The plan file and this report.

**Test Coverage:**
- New test cases: 14.
- Targeted run on the final tree: 1531 passed, 57 skipped.
- `ruff check` and `mypy` passed.
- The reviewer removed the loading rule in a copy. Tests failed then.

Test gate: targeted (42 tests), full suite left to the MR pipeline

The `targeted-tests.py select` script chose these files, because they cover the changed source files. All paths are under `memory/tests/`.

- `test_agent_recall.py`, `test_agent_recall_edges.py`, `test_agent_report_facts.py`, `test_calls_outside_transactions.py`
- `test_dedup_sweep_reads_pg.py`, `test_embedder_health_alert.py`, `test_embedder_health_load_state.py`, `test_enrichment_backlog_cursor.py`
- `test_erase_during_model_call.py`, `test_hidden_row_recall_pool.py`, `test_ingest_plan.py`, `test_injection_event_sweep.py`
- `test_knob_default_profile.py`, `test_local_embedder.py`, `test_local_embedder_cache.py`, `test_local_engine_defaults.py`
- `test_memory_admin_dispatch.py`, `test_memory_dedup_adjudicator.py`, `test_memory_dedup_sweep_read_forms.py`, `test_memory_enrichment_agent_id.py`
- `test_memory_enrichment_priority_lane.py`, `test_memory_injection_query_erasure.py`, `test_memory_injection_query_isolation.py`, `test_memory_mmr.py`
- `test_memory_query_construction.py`, `test_memory_recall_suppression.py`, `test_memory_recall_timing.py`, `test_memory_recall_user_id_widening.py`
- `test_memory_status_fields.py`, `test_memory_targeted_semantic_reads.py`, `test_recall_agent_scoped_readmit.py`, `test_recall_candidate_capture.py`
- `test_recall_loop_scope.py`, `test_recall_timing_line.py`, `test_reranker_background_push.py`, `test_reranker_switch_push.py`
- `test_service_app.py`, `test_subagent_hidden_row_isolation.py`, `test_subagent_turn_facts.py`, `test_subagent_turn_facts_backfill.py`
- `test_subagent_turn_facts_backfill_pg.py`, `test_subagent_turn_facts_pg.py`

**Merge**
The merge follows only if CI passes, the host reports the PR mergeable and no protected path changed.

**CI note**
The first CI run failed in the `embedder` job. An earlier text of this report held internal directory names. The tracked-file guard in `embedder/tests/test_public_surface_hygiene.py` refused them. This text holds none. The local test selection did not include that guard.

**Lessons and skills**
- The run is unattended, so it writes no lesson and creates no skill.
- Candidate lesson: run the tracked-file guard of `embedder/` after each new plan or report file.

**Knowledge base updates:** none. The repository has no knowledge base folder.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A long first model load can still raise an outage alert | debt | LOW | guarded | `embedder/embedder_service/app.py:237` | ghcp-dedupe-73a73076f43f | https://github.com/pythonlessons/memtrunk/issues/158 |
| The probe can raise on an answer that is not a JSON object | bug | LOW | guarded | `memory/memtrunk_memory/clients/embedder_client.py:388` | ghcp-dedupe-96d1a10b9384 | https://github.com/pythonlessons/memtrunk/issues/159 |
| The outage alert does not name a running load | debt | LOW | guarded | `memory/memtrunk_memory/observability/embedder_health_alert.py:106` | ghcp-dedupe-c731a29c7d4b | https://github.com/pythonlessons/memtrunk/issues/160 |
| The embedder client module is over the file size limit | debt | LOW | guarded | `memory/memtrunk_memory/clients/embedder_client.py:1` | ghcp-dedupe-29e0007eafa2 | https://github.com/pythonlessons/memtrunk/issues/161 |
| The local test selection misses the tracked-file guard | debt | LOW | guarded | `embedder/tests/test_public_surface_hygiene.py:155` | ghcp-dedupe-002e9bee95a2 | https://github.com/pythonlessons/memtrunk/issues/162 |
