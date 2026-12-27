## Plan Complete: Load-safe and clock-safe memory tests

Some memory tests no longer depend on the load of the machine or on the time of day. The change edits tests, plan files and `CHANGELOG.md`. It edits no product code. Pull request: https://github.com/pythonlessons/memtrunk/pull/274

**Issues**
- https://github.com/pythonlessons/memtrunk/issues/206
- https://github.com/pythonlessons/memtrunk/issues/237
- https://github.com/pythonlessons/memtrunk/issues/200
- https://github.com/pythonlessons/memtrunk/issues/240

**Phases Completed:** 2 of 2
1. ✅ Phase 1: Run time bounds and hang guard waits
2. ✅ Phase 2: Clock boundary faults

**What changed**
- Run time checks count CPU time of the thread with the garbage collector off.
- Hang guard waits in the benchmark tests are 120 s or more. Waits that a test proves something with did not change.
- `pinned_day` pins the day for the listed test files. Two cutoff tests bound their result by two clock reads. The recall log test uses one log window.

**Cause of the slow run (issue 240)**
- A full garbage collection inside one timed window counts as CPU time of the test thread. Its cost grows with the heap of the test worker.
- A forced run on Python 3.12 passed the 0.1 s limit with the old helper. The new helper stayed far below the limit.
- That this caused the CI failure is an inference. The run did not read the CI log. On Python 3.14 the forced run started no full collection.

**All Files Created/Modified:** the diff of the pull request. New files are `memory/tests/pinned_day_support.py` and `memory/tests/test_pinned_day_support.py`.

**Key Functions/Classes Added:**
- `cpu_seconds` in `memory/tests/_cpu_ratio.py`
- `pinned_day` in `memory/tests/pinned_day_support.py`

**Test Coverage:**
- New tests: the `cpu_seconds` cases in `test_cpu_ratio.py` and the two cases of `test_pinned_day_support.py`.
- Run: the selected files with `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q -n 3 --dist=worksteal`, in three parts. Results: 1359 passed and 61 skipped, 676 passed and 1 skipped, 948 passed. All exit 0.
- Run: `ruff check` and `mypy` on `memtrunk_memory` and `memtrunk_launcher`, exit 0.
- Run: `python -m pytest -q tests/test_public_surface_hygiene.py` in `embedder/`: 31 passed, exit 0.
- Run: the suspect files at 12:30, 14:01, 23:59 and 2030-06-01 UTC with a clock plugin, before the last fix commit. Six known tests failed because the plugin cannot move file times or TLS time. All other cases passed.
- Run: those six tests with `libfaketime` at the same four points: 6 passed each, exit 0.
- Left to CI: the full suite (job `memory`, Python 3.12, 3.13 and 3.14) and the PostgreSQL tests (job `memory-postgres`).

Test gate: targeted (58 tests), full suite left to the MR pipeline

- Reason: the project declares `Test gate: targeted` and a CI pipeline.
- Chosen files in `memory/tests/`: `test_agent_recall_edges`, `test_agent_report_facts`, `test_benchmark_empty_store`, `test_benchmark_recall_deadline`, `test_benchmark_reuse_passthrough`, `test_content_filters`, `test_cpu_ratio`, `test_dense_scope_sql`, `test_digest_split`, `test_digest_split_cap`, `test_digest_split_cap_wait`, `test_enrichment_retention_skip`, `test_home_paths`, `test_launcher_process_support`, `test_locomo_benchmark_fetch`, `test_locomo_benchmark_hardening`, `test_locomo_benchmark_interrupt`, `test_longmemeval_benchmark`, `test_memory_archive_pg`, `test_memory_dedup_adjudicator`, `test_memory_enrichment_lane_lookback`, `test_memory_outcome_instrument_v2`, `test_memory_query_construction`, `test_merge_shards_partial`, `test_pinned_day_support`, `test_public_benchmarks`, `test_public_qa_arms`, `test_public_qa_consolidation`, `test_public_qa_controls`, `test_public_qa_effort`, `test_public_qa_embedding_cache`, `test_public_qa_hook`, `test_public_qa_instrumentation`, `test_public_qa_keep_floor`, `test_public_qa_lookahead`, `test_public_qa_model_difference`, `test_public_qa_packer_mode`, `test_public_qa_preflight`, `test_public_qa_reader_prompt`, `test_public_qa_render`, `test_public_qa_reuse_launcher`, `test_public_qa_reuse_run`, `test_public_qa_row_cap`, `test_public_qa_row_excerpt`, `test_public_qa_row_exempt`, `test_public_qa_runner`, `test_public_qa_selection`, `test_public_qa_shard_from_run`, `test_public_qa_shards`, `test_public_qa_speakers`, `test_public_qa_stages`, `test_public_qa_thinking`, `test_recall_leg_bounds`, `test_retention_skip_split`, `test_skill_load_blocks`, `test_subagent_turn_facts`, `test_summarizer_xml_blocks`, `test_text_scrub_shapes`.
- `memory/tests/conftest.py` and `memory/tests/pinned_day_support.py` have no selected test. The job `memory` in `.github/workflows/ci.yml` runs them: `python -m pytest -n "${PYTEST_WORKERS:-auto}" --dist=worksteal -p no:cacheprovider -q`.

Revision cycles: 2

Reflection rows written: 2

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| The subagent turn filter runs on the event loop and can block it for seconds | bug | MEDIUM | guarded | `memory/memtrunk_memory/ingestion/subagent_turn_facts.py:529` | ghcp-dedupe-b0140ebbeea1 | https://github.com/pythonlessons/memtrunk/issues/275 |
| Two hostile input checks send more than the length limit, so they time only the refusal | debt | LOW | agent-ok | `memory/tests/test_agent_report_facts.py:383` | `memory/tests/test_agent_report_facts.py` | not filed: low risk |
| Two 60 s waits in a test that is not a benchmark test | debt | LOW | agent-ok | `memory/tests/test_consolidation_lookahead.py:635` | `memory/tests/test_consolidation_lookahead.py` | not filed: low risk |
| The growth ratio helpers keep the collector on | debt | LOW | agent-ok | `memory/tests/_cpu_ratio.py:124` | `memory/tests/_cpu_ratio.py` | not filed: low risk |
| Framework gap: reviewer-rejection, a clock audit brief missed tests with no clock read | debt | LOW | guarded | `agents/atlas.md:1` | `agents/atlas.md` | not filed: low risk |
| Framework gap: reviewer-rejection, no brief checked the install step of each CI job | debt | LOW | guarded | `agents/atlas.md:1` | `agents/atlas.md` | not filed: low risk |

**Lesson candidates (not written, unattended run)**
- A shared fixture must import only what every CI job that loads it installs. The job `memory-postgres` does not install the root package.
- A CPU time limit of a thread still includes full garbage collection pauses.
- A clock audit must force a day change between two product reads. A search for clock reads in test files is not enough.

**Skill candidate (not written, unattended run):** a clock audit that moves the day after the K-th product read of each test.

**Left on the machine on purpose:** the task worktree, until the pull request merges.

## Suspect tests for issue 200

Paths are relative to `memory/tests/`. "Midnight" means that 00:00 UTC fell between two clock reads.

| Test or group | Result |
|---|---|
| `test_memory_recall_stat.py` | repaired, by one pinned day (midnight split the count bucket) |
| `test_digest_summarizer_tail.py`, `test_fallback_summarizer.py` | repaired, by one pinned day (fallback spend cap) |
| `test_memory_dedup_adjudicator.py` | repaired, by one pinned day (spend cap) |
| `test_failed_digest_spend.py`, `test_adjudicator_charge_cancel.py`, `test_cancelled_discard_charge.py`, `test_mining_spend.py` | repaired, by one pinned day (stored spend) |
| `test_consolidation_lookahead.py`, `test_lookahead_early_call.py`, `test_lookahead_known_facts.py` | repaired, by one pinned day (run spend) |
| `test_memory_dedup_sweep_cursor.py`, `test_memory_dedup_sweep_report_reads.py` | repaired, by one pinned day (sweep spend bucket) |
| `test_mcp_and_hooks.py`, `test_hook_project_fold.py` | repaired, by one pinned day (session id of a day) |
| `test_local_service_launcher.py` | repaired, by one pinned day for the hooks and the launcher |
| `test_local_consolidation.py`, fallback cap wait case | repaired, by one pinned day (two hook runs and the status call read the day) |
| `test_erase_during_model_call.py`, spend cap case | repaired, by one pinned day (later ticks read the day again) |
| `test_public_qa_consolidation.py`, spend cap switch case | repaired, by one pinned day (the second digest read the day again) |
| `test_subagent_turn_facts.py`, buffered charge case | repaired, by `pinned_day` |
| `test_digest_split_cap.py`, `test_digest_split_cap_wait.py` | repaired, by one pinned day that also stamps the queue |
| `test_claim_owner.py`, spend day case | repaired, by one pinned day (the test read the day after the product) |
| `test_enrichment_retention_skip.py` | repaired, by one cache reset (midnight before the first tick cached empty scopes) |
| `test_digest_split.py` | repaired, by a longer hang guard (from 5 s to 60 s) |
| `test_recall_leg_bounds.py`, two log cases | repaired, by one log window (a 5 minute boundary gave 2 lines) |
| `test_memory_enrichment_lane_lookback.py`, two cutoff cases | repaired, by bounds from two reads (a stall of 5 s broke them) |
| `test_memory_outcome_instrument_v2.py`, maturation ceiling | repaired, by bounds from two reads (a stall of 5 s broke it) |
| `test_consolidation_statement_timeout_pg.py` | repaired, by one pinned day. It needs PostgreSQL and did not run here |
| `test_memory_enrichment_priority_lane.py`, `test_enrichment_backlog_cursor*.py` | safe, because offsets are 90 s at most in a 300 s window |
| `test_memory_access_write_daily.py` | safe, because the access clock is fixed |
| `test_recall_stat_health_pg.py` | safe, because both seeded days are well inside the 30 day window. It needs PostgreSQL and did not run here |
| `test_embedder_health_alert*.py`, `test_attempt_fence.py`, `test_attempt_guard.py` | safe, because a test clock drives them |
| `test_agent_report_*` | safe, because the tests inject the time |
| `test_dead_revive.py` | safe, because its future dates are in year 2999 |
| `test_shared_client_cancel.py` | safe, because the certificate is valid for 1 day on each side of now |
| Retention, archive, sweep gate and query erasure tests | safe, because dates are relative with a margin of 864 s or more |
| `test_live_sessions_content_settings.py` | safe, because its margin is 60 s |
| `test_memory_outcome_instrument_v2.py`, other offset case | safe, because its margin is 900 s |
| Single-run cap cases (subagent facts, agent report, selector) | safe, because one day read decides them |
| `test_public_qa_shards.py` offset cases | safe, because margins are 210 s or more |
| `test_digest_split_worker.py`, `test_digest_split_check.py` | safe, because a test helper or fixed input replaces waiting |
| `test_digest_provenance.py`, `test_tagged_claims_time.py` | safe for the day clock, because their limits use processor time |
| `test_project_runs_captured.py`, `test_keep_place_retention.py` | safe, because the fixed dates are years away from each cutoff |
| `test_retention_skip_hold.py`, `test_memory_archive_sweep.py` | safe, because each turn is days away from its window edge |
| `test_stored_place_writes.py` | safe, because the margins are hours |
| `test_retention_skip_split.py`, `test_claim_lease_races.py`, `test_claim_run.py`, `test_held_digest_mining.py` | safe, because a forced day change passed |
| `test_embedder_probe_answer.py` | safe, because the health cache lasts 60 s and the test fills it just before the read |

Limits of the audit
- The audit searched the suite by pattern. It did not read each test file.
- A forced day change between two product reads covered files that match words such as cap, spend or budget. It did not cover the other files.
- PostgreSQL tests did not run at the clock points.
- Six tests need a second clock method, because the first one does not move TLS time or file times. All six passed with `libfaketime` at the four clock points.
  - Three fail with the first method only when it moves the clock forward: `test_a_supervisor_does_not_restart_a_shard_when_the_heartbeat_is_stale`, `test_the_supervisor_prints_no_refusal_file_that_an_earlier_start_left` and `test_a_service_that_cannot_load_its_model_leaves_a_marker_and_hooks_wait`.
  - Three fail with it at 2030-06-01: `test_the_server_gives_http2_to_a_client_that_asks_for_it` and the two cases of `test_a_later_call_works_after_abandoned_answers`.
