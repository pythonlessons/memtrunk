## Plan Complete: Loose turn place and retention skip

Both issues are fixed in one pull request. A digest now places a turn with no project by the captured turns too. Enrichment reads a client text as the digest does. The entity graph has a stable order.

**Plan:** `20261226-214706-loose-turn-place-and-retention-skip-plan.md`
**Branch:** fix/loose-turn-and-retention-skip
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/267
**Issues:** https://github.com/pythonlessons/memtrunk/issues/213 and https://github.com/pythonlessons/memtrunk/issues/216

**Merge:** not merged. The owner reviews and merges.
- The change for issue 213 has risk HIGH.
- Issue 216 changed from `autonomy:agent-ok` to `autonomy:guarded` for this batch.
- The protected-path check ran on the branch before the first push: exit 0.

**Phases Completed:** 2 of 2
1. ✅ Phase 1: Retention skip rule and relation order
2. ✅ Phase 2: Place loose turns by captured turns

**Box of the group issue 216:** "entity_subgraph limits relations without an order" is done.

**Changed files:**
- `CHANGELOG.md`, `memory/README.md`
- `memory/memtrunk_memory/ingestion/enrichment.py`
- `memory/memtrunk_memory/repositories/`: `capture_inbox.py`, `erase_guard.py`, `erased_turns.py`, `retention_skip.py`, `stats.py`, `turn_history.py` (new), `unread_turns.py`
- `memory/tests/`: 12 files. Three are new: `places_lock_pg_cases.py`, `test_project_runs_captured.py`, `test_retention_skip_split.py`.

**Behavior that changes:**
- The parked expiry, the waiting count and the check before a store use the same place as the digest.
- The capture retention sweep stores places before it deletes.
- On PostgreSQL, retention batches of two ticks wait for each other.
- A capture sweep error no longer skips the other sweeps.
- The erase results do not change.

**PostgreSQL measurement:**
- Long sessions of 10,000 and 100,000 captured turns, a large archive and many parked sessions.
- Each statement stayed under 1 s at 100,000 captured turns. The pool timeout is 5 s.
- Growth was near linear.
- It ran before the later lock change. That change does not touch the reads.

**Fixed entries: evidence on `develop`**
- Placing: `unread_turns.py` called `placed_turns(user_id, [session_id])` with no history.
- Client text: `retention_skip.py` compared the start of the text with literals in `_client_text()`.
- Graph order: `stats.py` had `.limit(limit)` with no `order_by`.
- Sweep error: `enrichment.py` called `await _sweep_capture_inbox(sm)` outside the `try`.

**Test Coverage:**
- Run on the merged tree, in `memory/`: `python -m pytest -p no:cacheprovider -q -n 2 --dist=worksteal` with the selected files and `tests/test_digest_split*.py`: 1621 passed, 345 skipped (PostgreSQL), exit 0.
- `tests/test_digest_queue_pg.py` and `tests/test_capture_cross_path_dedupe_pg.py` on a throwaway PostgreSQL server: 12 passed, exit 0.
- `ruff check` and `mypy` on `memtrunk_memory` and `../memtrunk_launcher`: clean. One alembic head.
- `python -m pytest -q tests/test_public_surface_hygiene.py` in `embedder/`: 31 passed.
- File size check: 0 failures.
- Left to CI: the full memory suite (job `memory`) and the PostgreSQL list (job `memory (PostgreSQL)`).

Test gate: targeted (66 tests), full suite left to the MR pipeline

- Reason: the project declares `Test gate: targeted` and has a CI pipeline.
- Uncovered by the selector: `memory/memtrunk_memory/repositories/turn_history.py`. The CI job `memory` runs `python -m pytest -n "${PYTEST_WORKERS:-auto}" --dist=worksteal -p no:cacheprovider -q` in `memory/` (`.github/workflows/ci.yml`).
- Chosen tests, all in `memory/tests/`: test_advisory_lock_pg.py test_cancelled_discard_charge.py test_capture_cross_path_dedupe.py test_capture_cross_path_dedupe_pg.py test_consolidation_statement_timeout_pg.py test_dedup_sweep_reads_pg.py test_digest_client_turns.py test_early_sweep.py test_embed_worker_state.py test_enrichment_backlog_cursor.py test_enrichment_backlog_cursor_races.py test_enrichment_backlog_eligibility.py test_enrichment_retention_skip.py test_entity_browse_paging.py test_entity_subgraph.py test_erase_during_model_call.py test_erase_of_a_shown_fact.py test_erase_of_loose_turns.py test_erase_of_waiting_turns.py test_extension_erase_contract.py test_failed_digest_spend.py test_hidden_row_counts_pg.py test_keep_place_retention.py test_knob_default_profile.py test_local_capture_to_recall.py test_memory_access_write_daily.py test_memory_archive_batch.py test_memory_archive_pg.py test_memory_archive_sweep.py test_memory_enrichment_agent_id.py test_memory_enrichment_cascade_scan.py test_memory_enrichment_lane_lookback.py test_memory_enrichment_priority_lane.py test_memory_min_content_chars.py test_memory_retention_batches.py test_memory_retention_hold.py test_memory_retention_pg.py test_memory_retention_sweep_digest_gate.py test_migration_0020_overview_count_indexes.py test_migration_0023_hidden_row_marker_index.py test_migration_revisions_pg.py test_overview_backlog_counts.py test_parked_expiry.py test_parked_expiry_bound.py test_parked_expiry_budgets.py test_parked_expiry_line.py test_parked_expiry_order.py test_parked_expiry_projects.py test_project_runs.py test_project_runs_captured.py test_public_qa_consolidation.py test_recall_entity_tools.py test_restated_facts.py test_retention_skip_split.py test_session_erase_limits.py test_session_memory_reader_census.py test_session_memory_reader_census_checker.py test_stored_place_erase.py test_stored_place_rules.py test_stored_place_visibility.py test_stored_place_writes.py test_subagent_hidden_row_isolation.py test_subagent_turn_facts_purge_pg.py test_sweep_scopes.py test_unenriched_archive.py test_unread_turns.py

Revision cycles: 3

Reflection rows written: 3

**Run notes:**
- One worker created an empty file in the system temp folder against the run rule. It removed the file at once.
- The task worktree stays, with its virtual environment, because the pull request is open.

**Lesson candidates (not written, unattended run):**
- The CI PostgreSQL job runs a fixed list of files. A new PostgreSQL test must be in that list, or a listed file must import it.
- A deadlock test on a bulk delete must fix the query plan. Else it can pass without the lock.

**Skill candidate:** none.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A waiting turn can lose its place in narrow retention sweep cases | bug | MEDIUM | guarded | `memory/memtrunk_memory/repositories/erased_turns.py:216` | ghcp-dedupe-cb8187091f87 | https://github.com/pythonlessons/memtrunk/issues/268 |
| The archive sweep takes no places lock | bug | LOW | guarded | `memory/memtrunk_memory/repositories/session_memory_archive.py:36` | ghcp-dedupe-cb8187091f87 | https://github.com/pythonlessons/memtrunk/issues/268 |
| A parked expiry batch can hold mirror rows while it waits for the lock | bug | LOW | guarded | `memory/memtrunk_memory/repositories/erased_turns.py:304` | `memory/memtrunk_memory/repositories/erased_turns.py` | not filed: low risk |
| The CI PostgreSQL job skips some PostgreSQL test files | debt | LOW | guarded | `.github/workflows/ci.yml:122` | `.github/workflows/ci.yml` | not filed: low risk |
| A client text can get one row on the first tick in `active-days` mode | bug | LOW | agent-ok | `memory/memtrunk_memory/repositories/retention_skip.py:1` | `memory/memtrunk_memory/repositories/retention_skip.py` | not filed: low risk |
| An old turn that arrives between two reads can get one row | bug | LOW | agent-ok | `memory/memtrunk_memory/repositories/retention_skip.py:1` | `memory/memtrunk_memory/repositories/retention_skip.py` | not filed: low risk |
| The waiting count can be one low while a turn arrives | bug | LOW | agent-ok | `memory/memtrunk_memory/repositories/digest_backlog.py:13` | `memory/memtrunk_memory/repositories/digest_backlog.py` | not filed: low risk |
| Very large inboxes read client texts again on each call | debt | LOW | agent-ok | `memory/memtrunk_memory/repositories/retention_skip.py:61` | `memory/memtrunk_memory/repositories/retention_skip.py` | not filed: low risk |
| Many client turn ids reach the statement timeout | bug | LOW | agent-ok | `memory/memtrunk_memory/repositories/retention_skip.py:1` | `memory/memtrunk_memory/repositories/retention_skip.py` | fixed in this run |
| Framework gap: reviewer-rejection in `skills/implementation-workflow` (two rows) | debt | LOW | guarded | `skills/implementation-workflow/PROOF.md:1` | `skills/implementation-workflow/PROOF.md` | not filed: low risk |
| Framework gap: reviewer-rejection in `agents/atlas.md` | debt | LOW | guarded | `agents/atlas.md:1` | `agents/atlas.md` | not filed: low risk |

**Knowledge base updates:** none. The project has no knowledge base folder.
