## Plan Complete: Drop found-row ids when recall goes off

A session no longer keeps the number of a found memory row when recall is off for the project of that row. The saved block stays. With no switch change, the sent bytes and the id list do not change.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/254
**PR:** https://github.com/pythonlessons/memtrunk/pull/297

**Phases Completed:** 1 of 1
1. Phase 1: Record and forget the project of each found row

**Design**

- The session id list records a project for each found id.
- The next normal request that keeps the saved block removes the ids of the projects with recall off.
- The issue suggests that the block records these projects. That drops a block for a row that it does not show. This run did not choose that design.
- A request in flight keeps the list that it holds. Ids that reach that list later also reach the new list.

**Assumptions**

- The removal is lazy. It happens at the next request that checks the saved block, as for the block itself.
- The `row_count` of the seeded subagent event can be lower after a switch goes off. The final review did not treat this as a fault.

**All Files Created/Modified:**
- `memory/memtrunk_memory/injection/ledger_erase.py`
- `memory/memtrunk_memory/injection/share_check.py`
- `memory/memtrunk_memory/injection/ledger.py`
- `memory/memtrunk_memory/injection/loop_reading.py`
- `memory/memtrunk_memory/injection/recall_injection.py`
- `memory/memtrunk_memory/injection/loop_context.py`
- `memory/tests/test_switch_and_own_rows.py`
- `memory/README.md`
- `CHANGELOG.md`
- `plans/20261227-184311-found-row-projects-plan.md`

**Key Functions/Classes Added:**
- `FoundIds`
- `_forget_off_ids`

**Fixed entry evidence**

- `git show origin/develop:memory/memtrunk_memory/injection/recall_injection.py`, line 695: `ledger.seen_ids.update(result_ids)`. It adds the id of each found row.
- On the `develop` sources, the check removes no id. The final review ran the new tests there: 9 cases failed and 74 passed.

**Test Coverage:**
- Run in `memory/`, on the 54 selected files: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -n 2 --dist=worksteal -p no:cacheprovider -q`. Result: 2126 passed, 52 skipped, exit 0. The run had the last code change.
- `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`: exit 0.
- `python -m mypy memtrunk_memory ../memtrunk_launcher`: no issues in 355 source files, exit 0.
- In `embedder/`: `python -m pytest -q tests/test_public_surface_hygiene.py`: 31 passed, exit 0.
- Line counts: `ledger.py` 519, `recall_injection.py` 1964, `loop_reading.py` 762. None grew.
- Red controls: the final review ran 10 mutants. Each one failed at least one test.
- Left to CI: the full suite (job `memory`) and the PostgreSQL tests (job `memory-postgres`).

Test gate: targeted (54 tests), full suite left to the MR pipeline

Reason: the project declares `Test gate: targeted` with a CI pipeline. The selector chose these files in `memory/tests/`:

test_agent_recall_isolation.py test_agent_recall_render.py test_agent_reports_replay_consent.py test_candidate_scorer_seam.py test_content_settings_erase.py test_erase_marks.py test_extension_erase_contract.py test_extension_selection_seam.py test_injection_pack_order.py test_injection_row_excerpt.py test_knob_default_profile.py test_ledger_erase_forms.py test_ledger_erase_guards.py test_local_selection.py test_mcp_selection.py test_memory_access_write_daily.py test_memory_inblock_dedup_injection.py test_memory_outcome_instrument_v2.py test_memory_recall_query_capture.py test_memory_recall_stat.py test_memory_recall_suppression.py test_own_and_shared_rows.py test_own_rows_ledger.py test_own_rows_recall.py test_own_rows_tool.py test_pack_density.py test_project_pool_checks.py test_project_pool_guards.py test_project_pool_keys.py test_project_share_pg.py test_public_qa_row_excerpt.py test_public_qa_selection.py test_recall_agent_scoped_readmit.py test_recall_correlation_and_scope.py test_recall_disconnect.py test_recall_hop_cases.py test_recall_injection_floor.py test_recall_limits.py test_recall_loop_scope.py test_recall_places.py test_recall_session_replay_cases.py test_recall_timing_line.py test_saved_block_switch.py test_session_erase_limits.py test_share_needs_organization.py test_share_scope.py test_shared_item_fields.py test_subagent_recall_event.py test_subagent_recall_mode.py test_subagent_recall_own_paths.py test_subagent_recall_readmit_scope.py test_subagent_recall_shared_key.py test_summarizer_owner_scoped_key.py test_switch_and_own_rows.py

The selector found no test for `memory/memtrunk_memory/injection/loop_context.py`, where only a docstring changed. The CI job covers it. `.github/workflows/ci.yml` runs `on: pull_request:`. Its job `memory` (`name: memory (py${{ matrix.python-version }})`) has the step `Tests (SQLite)` with the line `python -m pytest -n "${PYTEST_WORKERS:-auto}" --dist=worksteal -p no:cacheprovider -q`. The job default sets `working-directory: memory`. The final review checked this quote.

**Reviews**

- Phase review: APPROVED, with two MINOR findings. The run fixed both.
- Final review of the integrated diff: APPROVED. It is a phase review of this run.

Revision cycles: 0

Reflection rows written: 0

**Lesson and skill candidates**

None.

**Left on this machine**

The task worktree stays until the merge. The teardown step removes it after a verified merge.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A refused service hop save records the projects of the shown rows, and an in-process one does not | debt | LOW | agent-ok | memory/memtrunk_memory/injection/ledger.py:417 | memory/memtrunk_memory/injection/ledger.py | not filed: low risk |
| A request with own rows only works on a copy of the id list, so its hop ids do not reach the session | debt | LOW | agent-ok | memory/memtrunk_memory/injection/recall_injection.py:729 | memory/memtrunk_memory/injection/recall_injection.py | not filed: low risk |
| The link from a replaced id list works in one direction only | debt | LOW | agent-ok | memory/memtrunk_memory/injection/ledger_erase.py:86 | memory/memtrunk_memory/injection/ledger_erase.py | not filed: low risk |
| A direct caller of `run_hop` without `exclude_scope` gets no project filter | debt | LOW | guarded | memory/memtrunk_memory/injection/loop_reading.py:646 | memory/memtrunk_memory/injection/loop_reading.py | not filed: low risk |
| A running in-process hop added its ids to the replaced list only | bug | LOW | agent-ok | memory/memtrunk_memory/injection/share_check.py:149 | memory/memtrunk_memory/injection/share_check.py | fixed in this run |
| A sentence about a running request was not true for each request | doc | LOW | agent-ok | memory/README.md:274 | memory/README.md | fixed in this run |
