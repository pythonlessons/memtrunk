## Plan Complete: Type the health probe answer and show a disabled embedder

The health probe now checks the type of each `/healthz` field. A disabled embedder has the health status `disabled`, not `unhealthy`. The connection test says that the embedder is disabled.

**Pull request:** https://github.com/pythonlessons/memtrunk/pull/265 (base `develop`)
**Issues:** https://github.com/pythonlessons/memtrunk/issues/175, https://github.com/pythonlessons/memtrunk/issues/209

**Phases Completed:** 1 of 1
1. Phase 1: Probe answer types and the `disabled` status. Phase review APPROVED. Final review APPROVED.

**All Files Created/Modified:**
- `memory/memtrunk_memory/clients/embedder_control.py`
- `memory/memtrunk_memory/clients/embedder_router.py`
- `memory/memtrunk_memory/clients/embedder_client.py`
- `memory/memtrunk_memory/admin/embedder.py`
- `memory/memtrunk_memory/service_workers.py`
- `memory/memtrunk_memory/observability/embedder_health_alert.py`
- `memory/tests/test_embedder_probe_answer.py` (new)
- `memory/tests/test_embedder_health_load_state.py`
- `memory/README.md`, `embedder/README.md`, `CHANGELOG.md`

**Key Functions/Classes Added:**
- `_of_type` in `clients/embedder_control.py`

**Evidence for the Fixed entries**, from `git show origin/develop:<path>`:
- `memory/memtrunk_memory/clients/embedder_control.py:77` was `"status": "ok" if body.get("embedder") else "unhealthy",`. The text `"false"` gave `ok`, and a disabled embedder gave `unhealthy`.
- `memory/memtrunk_memory/clients/embedder_control.py:79` was `"model": body.get("model"),`, with no type check.
- `memory/memtrunk_memory/admin/embedder.py` had one branch for status `disabled`, for a missing URL only. A disabled embedder got `ok: false` with no error.

**Test Coverage:**
- New test file: `memory/tests/test_embedder_probe_answer.py`.
- Run in `memory/`: the selected tests below with `-n 2`: 1621 passed, 57 skipped, exit 0.
- Run in `memory/`: `pytest` on seven embedder and status test files with `-n 2`: 271 passed, exit 0.
- Run in `memory/`: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`: exit 0.
- Run in `memory/`: `python -m mypy memtrunk_memory ../memtrunk_launcher`: no issues in 342 files, exit 0.
- Red control: with the changed modules from `origin/develop`, the two probe test files gave 41 failed and 42 passed.
- Left to CI: the full `memory` suite and the `embedder` suite, in `ci.yml`.

Test gate: targeted (46 tests), full suite left to the MR pipeline

The selector chose these files in `memory/tests/`, because they cover the changed files:
`test_admin_stream_close.py`, `test_agent_recall.py`, `test_agent_recall_edges.py`, `test_agent_report_facts.py`, `test_calls_outside_transactions.py`, `test_dedup_sweep_reads_pg.py`, `test_embedder_health_alert.py`, `test_embedder_health_load_state.py`, `test_embedder_probe_answer.py`, `test_embedder_reset.py`, `test_enrichment_backlog_cursor.py`, `test_erase_during_model_call.py`, `test_hidden_row_recall_pool.py`, `test_ingest_plan.py`, `test_injection_event_sweep.py`, `test_knob_default_profile.py`, `test_local_embedder.py`, `test_local_embedder_cache.py`, `test_local_engine_defaults.py`, `test_memory_admin_dispatch.py`, `test_memory_dedup_adjudicator.py`, `test_memory_dedup_sweep_read_forms.py`, `test_memory_enrichment_agent_id.py`, `test_memory_enrichment_priority_lane.py`, `test_memory_injection_query_erasure.py`, `test_memory_injection_query_isolation.py`, `test_memory_mmr.py`, `test_memory_query_construction.py`, `test_memory_recall_suppression.py`, `test_memory_recall_timing.py`, `test_memory_recall_user_id_widening.py`, `test_memory_status_fields.py`, `test_memory_targeted_semantic_reads.py`, `test_recall_agent_scoped_readmit.py`, `test_recall_candidate_capture.py`, `test_recall_correlation_and_scope.py`, `test_recall_loop_scope.py`, `test_recall_timing_line.py`, `test_reranker_background_push.py`, `test_reranker_switch_push.py`, `test_service_app.py`, `test_subagent_hidden_row_isolation.py`, `test_subagent_turn_facts.py`, `test_subagent_turn_facts_backfill.py`, `test_subagent_turn_facts_backfill_pg.py`, `test_subagent_turn_facts_pg.py`.

Revision cycles: 0

Reflection rows written: 0

**Assumptions:** see the plan file. The run took the recommended defaults.

**On the machine:** the run keeps nothing on purpose. It removes its worktree after the merge.

**Lessons and skills:** no candidate.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A very large integer `dim` fails the database write | bug | LOW | guarded | `memory/memtrunk_memory/service_workers.py:222` | `memory/memtrunk_memory/service_workers.py` | not filed: low risk |
| An older changelog entry says that `embedderState` passes as sent | doc | LOW | guarded | `CHANGELOG.md:70` | `CHANGELOG.md` | not filed: low risk |
| The router can still draw a disabled endpoint when no endpoint looks healthy | debt | LOW | guarded | `memory/memtrunk_memory/clients/embedder_router.py:182` | `memory/memtrunk_memory/clients/embedder_router.py` | not filed: low risk |
| A client outside this repository must not read "not `unhealthy`" as healthy | debt | LOW | guarded | `memory/memtrunk_memory/clients/embedder_control.py:93` | `memory/memtrunk_memory/clients/embedder_control.py` | not filed: low risk |
| Stale probe docstring about the health sampler | doc | LOW | guarded | `memory/memtrunk_memory/clients/embedder_control.py:53` | `memory/memtrunk_memory/clients/embedder_control.py` | fixed in this run |
| Stale router docstring about the health sampler | doc | LOW | guarded | `memory/memtrunk_memory/clients/embedder_router.py:146` | `memory/memtrunk_memory/clients/embedder_router.py` | fixed in this run |
| The embedder README said that the sample is `unhealthy` | doc | LOW | guarded | `embedder/README.md:49` | `embedder/README.md` | fixed in this run |
| The `denseLive` reason named a failed probe only | debt | LOW | guarded | `memory/memtrunk_memory/clients/embedder_client.py:225` | `memory/memtrunk_memory/clients/embedder_client.py` | fixed in this run |
