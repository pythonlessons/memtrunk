## Plan Complete: Keep waiting turns in place and steady the count tests

**Issue:** https://github.com/pythonlessons/memtrunk/issues/268
**Batch:** https://github.com/pythonlessons/memtrunk/issues/268, https://github.com/pythonlessons/memtrunk/issues/253
**PR:** https://github.com/pythonlessons/memtrunk/pull/277

A waiting turn with no project now keeps its place in two more retention cases. The archive sweep also takes the places lock. The count tests no longer read a real time limit. Two cases of issue 268 stay, and `memory/README.md` says why.

**Phases Completed:** 1 of 1
1. Phase 1: Fix the place loss cases and remove the clock from the count tests. The phase review approved it after one revision cycle. The final whole-task review approved the final tree.

**CI fault after the first push**
- Job `memory (py3.12)` gave a teardown error in `tests/test_public_qa_shards.py`. The new shared fixture had asked for `monkeypatch`, so each test patch stayed active during other teardowns.
- Commit `4599aad` gives the fixture its own patch context. The final reviewer approved the tree at that commit.
- The test counts below belong to the tree before that commit. For the fix, seven test files gave 265 passed, 1 skipped, exit 0. CI runs the full suite on the new head.

**Result for each case**

| Case | Result |
|---|---|
| 268: a turn arrives while or after a sweep deletes its earlier turn | Stays. A sweep stores a place only on a turn that exists. A fix needs new stored data. |
| 268: enrichment meets a sweep of its captured turn | Fixed on PostgreSQL. SQLite has one writer, so it has no such case. |
| 268: the archive sweep stores no place | Fixed. |
| 268: two turns of different projects with one time | Stays. A client can send distinct times. |
| 268: the archive sweep takes no places lock | Fixed on PostgreSQL. |
| 253: the count test depends on the runner speed | Commit `09238d3` had given the named test a longer limit. This run removes the limit for all count tests. |

**All Files Created/Modified:**
- `memory/memtrunk_memory/repositories/session_memory_archive.py`
- `memory/memtrunk_memory/repositories/erased_turns.py`
- `memory/memtrunk_memory/repositories/stored_places.py`
- `memory/memtrunk_memory/repositories/erase_guard.py`
- `memory/memtrunk_memory/ingestion/enrichment.py`
- `memory/memtrunk_memory/shared/extensions.py`
- `memory/tests/conftest.py`
- `memory/tests/keep_place_pg_cases.py`
- `memory/tests/places_lock_pg_cases.py`
- `memory/tests/test_advisory_lock_pg.py`
- `memory/tests/test_erase_of_waiting_turns.py`
- `memory/tests/test_keep_place_retention.py`
- `memory/tests/test_memory_archive_sweep.py`
- `memory/tests/test_stored_place_writes.py`
- `memory/README.md`
- `CHANGELOG.md`
- The plan file of this run.

**Key Functions/Classes Added:**
- `stored_places.hold_turns`
- The `hold` option of `erase_guard.surviving_turns`
- Archive model support in `erased_turns.keep_places`

**Evidence for the Fixed entries**
- Archive sweep: on the base branch, `session_memory_archive.delete_older_than` is one `DELETE` with no place read. The new SQLite tests failed on the base production code, 4 failed.
- Enrichment: the two `captured` orders of the sweep and enrichment test failed on the base production code.
- Lock: the new archive lock test raised `DeadlockDetectedError` on the base production code.
- Count tests: `git show origin/develop:memory/memtrunk_memory/repositories/erased_turns.py` has `_COUNT_SECONDS: Final = 2.0`. With the value at 0.0, count tests with no patch of their own failed.

**Test Coverage:**
- New tests: `test_the_archive_sweep_stores_the_place_before_its_delete`, `test_the_archive_sweep_leaves_out_only_the_rows_of_a_user_whose_erase_runs`, `test_a_failed_read_of_a_place_deletes_no_archived_turn`, `test_the_archive_sweep_stores_its_places_after_the_memory_sweep`, `test_the_archive_sweep_locks_no_memory_row`, `test_the_enrichment_holds_the_free_turns_in_id_order_on_postgresql`, `test_sqlite_runs_no_statement_to_hold_a_captured_turn`. The sweep and enrichment test now also covers the capture sweep.
- Final run in `memory/`, SQLite: `python -m pytest -n 2 --dist=worksteal -p no:cacheprovider -q <68 files>`: 5839 passed, 23 skipped, exit 0.
- Final run in `memory/`, PostgreSQL: `python -m pytest -p no:cacheprovider -q -rs <6 files>`: 271 passed, 0 skipped, exit 0.
- `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`: exit 0.
- `python -m mypy memtrunk_memory ../memtrunk_launcher`: no issues in 347 files, exit 0.
- `tests/test_public_surface_hygiene.py` in `embedder/` before the first push: 31 passed, exit 0.
- Left to CI: the full SQLite suite for Python 3.12, 3.13 and 3.14 in job `memory`, the other PostgreSQL files in job `memory-postgres`, and the other jobs of `.github/workflows/ci.yml`.

Test gate: targeted (74 tests), full suite left to the MR pipeline

Reason: `CLAUDE.md` declares `Test gate: targeted` and a CI pipeline. The selector chose these files in `memory/tests/`: `test_advisory_lock_pg`, `test_archive_export`, `test_cancelled_discard_charge`, `test_consolidation_statement_timeout_pg`, `test_dedup_sweep_reads_pg`, `test_derived_stage_scrub`, `test_digest_client_turns`, `test_early_sweep`, `test_embed_worker_state`, `test_enrichment_backlog_cursor`, `test_enrichment_backlog_cursor_races`, `test_enrichment_backlog_eligibility`, `test_enrichment_retention_skip`, `test_entity_delete_relations`, `test_entity_orphan_cleanup`, `test_erase_during_model_call`, `test_erase_of_a_shown_fact`, `test_erase_of_loose_turns`, `test_erase_of_waiting_turns`, `test_erasure_gaps`, `test_extension_erase_contract`, `test_extension_registration_and_erasure`, `test_extension_selection_seam`, `test_failed_digest_spend`, `test_healthz_selection`, `test_healthz_selection_status`, `test_injection_pack_order`, `test_keep_place_retention`, `test_knob_default_profile`, `test_ledger_erase_guards`, `test_local_capture_to_recall`, `test_local_selection`, `test_mcp_selection`, `test_memory_access_write_daily`, `test_memory_admin_dispatch`, `test_memory_archive_batch`, `test_memory_archive_pg`, `test_memory_archive_sweep`, `test_memory_dedup_label_hook`, `test_memory_dedup_label_purge`, `test_memory_enrichment_agent_id`, `test_memory_enrichment_cascade_scan`, `test_memory_enrichment_lane_lookback`, `test_memory_enrichment_priority_lane`, `test_memory_inblock_dedup_injection`, `test_memory_min_content_chars`, `test_memory_recall_query_capture`, `test_memory_retention_batches`, `test_memory_retention_hold`, `test_memory_retention_pg`, `test_memory_retention_sweep_digest_gate`, `test_package_self_contained`, `test_parked_expiry`, `test_parked_expiry_bound`, `test_parked_expiry_budgets`, `test_parked_expiry_line`, `test_parked_expiry_order`, `test_parked_expiry_projects`, `test_principal_and_purge_erasure`, `test_project_pool_guards`, `test_project_runs_captured`, `test_public_qa_arms`, `test_public_qa_consolidation`, `test_public_qa_selection`, `test_recall_correlation_and_scope`, `test_retention_skip_hold`, `test_session_erase_limits`, `test_stored_place_rules`, `test_stored_place_visibility`, `test_stored_place_writes`, `test_subagent_turn_fact_run_purge`, `test_subagent_turn_facts_purge_pg`, `test_sweep_scopes`, `test_user_purge_sources`.

The selector exited 1. It had no test for two paths.
- `memory/tests/conftest.py` and `memory/memtrunk_memory/repositories/stored_places.py`: job `memory` in `.github/workflows/ci.yml` runs on `pull_request` (line 4) with `working-directory: memory` (line 27). Line 62 runs `python -m pytest -n "${PYTEST_WORKERS:-auto}" --dist=worksteal -p no:cacheprovider -q`. The final reviewer checked this quote.

Revision cycles: 1

Reflection rows written: 1

**Protected paths and merge:** `protected-paths.py check` exited 0 on the tree of the first push. The run checks again before a merge. The merge result goes into a comment on the PR.

**Late comments:** the run read the comments of both issues at 2026-12-27T07:24Z and found no late finding.

**Limits that stay**
- A capture sweep with no waiting turn can deadlock with enrichment. The base code allowed this too. Enrichment now holds the lock a little longer.
- The archive sweep now reads places for each batch. The archive table has no session index. The run did not measure the cost on a large archive. A failed read deletes nothing.
- The archive sweep now writes memory rows that it did not lock first. It can deadlock with a digest stamp. PostgreSQL then ends one transaction.

**Candidates for lessons and skills (not written, unattended run)**
- Lesson: `memory/tests/test_memory_archive_pg.py` runs the SQLite erase scenarios again. A fixture in one SQLite module does not cover that run.
- Skill: none.

**What stays on this machine:** the task worktree `.claude/worktrees/waiting-turn-place-cases` stays until the PR merges. The primary checkout holds one new row in the reflection queue.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Capture sweep and enrichment can deadlock | debt | LOW | guarded | `memory/memtrunk_memory/repositories/erased_turns.py:275` | `memory/memtrunk_memory/repositories/erased_turns.py:275` | not filed: low risk |
| Archive sweep reads places with no session index | debt | LOW | guarded | `memory/memtrunk_memory/repositories/session_memory_archive.py:36` | `memory/memtrunk_memory/repositories/session_memory_archive.py:36` | not filed: low risk |
| Place writes can deadlock with a digest stamp | debt | LOW | guarded | `memory/memtrunk_memory/repositories/erased_turns.py:146` | `memory/memtrunk_memory/repositories/erased_turns.py:146` | not filed: low risk |
| Two docstrings named only two sweeps | doc | LOW | agent-ok | `memory/tests/places_lock_pg_cases.py:1` | `memory/tests/places_lock_pg_cases.py:1` | fixed in this run |
| Extension guard text said that it never waits | doc | LOW | agent-ok | `memory/memtrunk_memory/shared/extensions.py:37` | `memory/memtrunk_memory/shared/extensions.py:37` | fixed in this run |
| One service app test failed once in a run with a forced time limit | debt | LOW | guarded | `memory/tests/test_service_app.py:1` | `memory/tests/test_service_app.py:1` | not filed: low risk |
| Framework gap: reviewer-rejection in skills/negative-control-testing/SKILL.md | debt | LOW | guarded | `skills/negative-control-testing/SKILL.md:1` | `skills/negative-control-testing/SKILL.md:1` | not filed: low risk |
