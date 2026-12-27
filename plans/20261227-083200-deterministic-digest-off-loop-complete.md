## Plan Complete: Run the deterministic digest off the event loop

**Issue:** https://github.com/pythonlessons/memtrunk/issues/279
**PR:** https://github.com/pythonlessons/memtrunk/pull/280

The default summarizer now makes its digest in a worker thread. A large backlog no longer blocks the event loop for seconds. The digest output does not change.

**Phases Completed:** 2 of 2
1. Move the deterministic summarizer to its own module
2. Run the digest in a worker thread

**All Files Created/Modified:**
- `memory/memtrunk_memory/ingestion/extractive_summarizer.py` (new)
- `memory/memtrunk_memory/ingestion/summarizer.py` (shorter)
- `memory/memtrunk_memory/shared/knob_defaults_recall.py` (comment)
- `memory/tests/test_extractive_summarizer_off_loop.py` (new)
- `CHANGELOG.md`

**Loop lag**

The figure is the longest loop gap during one digest. The final review measured it on one development host.

| Turns x size in characters | Before | After |
|---|---|---|
| 2890 x 1000 | 2393 ms | 79 ms |
| 29 x 100,000 | 2196 ms | 108 ms |
| 3 x 1 MiB | 2902 ms | 290 ms |
| 12 x 1 MiB | 12077 ms | 388 ms |

With 5 digests of about 2.89M characters at once, the phase review measured 12246 ms before and 270 ms after.

**Evidence for the Fixed entry**

`git show origin/develop:memory/memtrunk_memory/ingestion/summarizer.py` at `6d55491`:
- Line 720 defines `async def summarize_session`, and its body has no `await`.
- Lines 730 and 801 scrub each turn on the loop.
- Line 800 awaits `summarize_session`.

**Test Coverage:**
- New test file: `memory/tests/test_extractive_summarizer_off_loop.py`.
- Red control: the new test on the code before the offload gave 10 failed and 2 passed, exit 1. The 2 passed cases guard the budget read, which the old code did on the loop.
- Red control: one mutant for each part of the computation failed its own case.
- Run, in `memory/`: `MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest -n 2 --dist=worksteal -p no:cacheprovider -q` on the chosen files. Result: 1473 passed, exit 0.
- Run, in `memory/`: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`, exit 0.
- Run, in `memory/`: `python -m mypy memtrunk_memory ../memtrunk_launcher`, no issues, exit 0.
- Run, in `embedder/`: `python -m pytest -q tests/test_public_surface_hygiene.py` with the `memory/` venv: 31 passed, exit 0.
- Left to CI: the full `memory/` and `embedder/` suites and the PostgreSQL cases.

Test gate: targeted (51 tests), full suite left to the MR pipeline

The reason is the `Test gate: targeted` line and the declared CI pipeline. `targeted-tests.py select` chose these files in `memory/tests/`:
`test_agent_report_facts.py`, `test_attempt_guard.py`, `test_consolidation_lookahead.py`, `test_dead_revive.py`, `test_derived_claim_scrub.py`, `test_derived_row_scrub.py`, `test_derived_stage_scrub.py`, `test_digest_chunk_coverage.py`, `test_digest_provenance.py`, `test_digest_runs.py`, `test_digest_split.py`, `test_digest_split_cap.py`, `test_digest_split_cap_wait.py`, `test_digest_split_check.py`, `test_digest_split_worker.py`, `test_digest_summarizer_tail.py`, `test_extractive_summarizer_off_loop.py`, `test_failed_digest_spend.py`, `test_fallback_summarizer.py`, `test_gateway_url.py`, `test_hidden_row_recall_pool.py`, `test_ingest_plan.py`, `test_knob_default_groups.py`, `test_knob_default_profile.py`, `test_local_consolidation.py`, `test_lookahead_early_call.py`, `test_lookahead_known_facts.py`, `test_memory_dedup_adjudicator.py`, `test_memory_dedup_verdict_fields.py`, `test_memory_digest_pitfall.py`, `test_memory_targeted_semantic_reads.py`, `test_mining_spend.py`, `test_model_unserved_marker.py`, `test_project_rotation.py`, `test_public_qa_consolidation.py`, `test_public_qa_preflight.py`, `test_public_qa_reuse_run.py`, `test_raw_summarizer_default_base_url.py`, `test_shared_item_fields.py`, `test_subagent_hidden_row_isolation.py`, `test_subagent_turn_facts.py`, `test_subagent_turn_facts_backfill.py`, `test_subagent_turn_filter.py`, `test_summarizer_accept_truncated.py`, `test_summarizer_call_log.py`, `test_summarizer_env.py`, `test_summarizer_quota_classification.py`, `test_summarizer_xml_blocks.py`, `test_tagged_claims_time.py`, `test_unavailable_defer.py`, `test_upstream_status_marker.py`.

Revision cycles: 0

Reflection rows written: 0

**Lesson candidates (not written, because the run is unattended)**
- `knob_snapshot` writes a memo and is not thread safe. Read a setting on the loop before an `asyncio.to_thread` hop.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| One long regex call on a very large turn can still hold the loop | debt | LOW | agent-ok | `memory/memtrunk_memory/shared/text_scrub.py:668`, `memory/memtrunk_memory/ingestion/concepts.py:45`, `memory/memtrunk_memory/shared/entities.py:185` | `memory/memtrunk_memory/shared/text_scrub.py` | not filed: low risk |
| Digests that run at once share the default executor with the DNS check | debt | LOW | agent-ok | `memory/memtrunk_memory/shared/platform/net_guard.py:35` | `memory/memtrunk_memory/shared/platform/net_guard.py` | not filed: low risk |
| The consolidation pass checks each backlog turn on the loop (cost not measured) | debt | LOW | agent-ok | `memory/memtrunk_memory/ingestion/digest_input.py:65` | `memory/memtrunk_memory/ingestion/digest_input.py` | not filed: low risk |
| The contamination shadow loop runs on the loop when it is on (cost not measured) | debt | LOW | agent-ok | `memory/memtrunk_memory/ingestion/consolidation.py:1109` | `memory/memtrunk_memory/ingestion/consolidation.py` | not filed: low risk |
| The pure move is a commit of this PR, not a separate PR | debt | LOW | agent-ok | `memory/memtrunk_memory/ingestion/extractive_summarizer.py:1` | `memory/memtrunk_memory/ingestion/extractive_summarizer.py` | not filed: low risk |
| The plan does not hold the loop lag figures | doc | LOW | agent-ok | the plan file of this run, line 44 | the plan file of this run | fixed in this run |

**Left on the machine:** nothing on purpose. The merge step removes the task worktree.
