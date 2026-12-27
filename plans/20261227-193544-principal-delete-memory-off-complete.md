## Plan Complete: Keep the waiting turns of a user with memory off after a principal delete

A delete or a prune of the principal mirror now keeps a closed row for a user whose memory is off. The held turns of that user reach no embedder. The change erases no captured data and needs no migration.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/291
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/294

**Phases Completed:** 1 of 1
1. Phase 1: Keep a closed principal row at delete and prune

**All Files Created/Modified:**
- `memory/memtrunk_memory/repositories/principal_tombstone.py` (new)
- `memory/memtrunk_memory/repositories/principals.py`
- `memory/memtrunk_memory/repositories/session_memory_archive.py`
- `memory/tests/test_principal_delete_memory_off.py` (new)
- `memory/tests/test_principal_delete_memory_off_pg.py` (new)
- `memory/README.md`
- `CHANGELOG.md`

**Key Functions Added:**
- `drop_principals`, `live_role`, and the `LIVE` filter

**Decisions and assumptions**
- The owner triage comment recommended this direction: the turns stay stored and reach no embedder.
- "Off" has the meaning of the enrichment selection. An admin Deep forbid alone does not count.
- With auth off, or with memory on, the delete removes the row as before.
- A later `PUT` with memory on releases the held turns.
- The closed row carries the reserved role `memtrunk:deleted`. A push cannot store that value.
- The delete locks the named rows first. Without the lock, a switch push on PostgreSQL could be lost.
- Users that were deleted before this change have no row. The change does not repair them.

**Test Coverage:**
- Run in `memory/` with `MEMTRUNK_MEMORY_EXTENSIONS=off` on the final tree:
    - `python -m pytest -n 2 --dist=worksteal -p no:cacheprovider -q` on the chosen test files: 899 passed, 1 skipped, exit 0.
    - `python -m pytest -p no:cacheprovider -q tests/test_principal_delete_memory_off.py`: 15 passed, exit 0.
    - `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`: exit 0.
    - `python -m mypy memtrunk_memory ../memtrunk_launcher`: exit 0.
- Run in `embedder/`: `python -m pytest -q -p no:cacheprovider tests/test_public_surface_hygiene.py`: 31 passed, exit 0.
- PostgreSQL, local container: `tests/test_principal_delete_memory_off_pg.py` passed, exit 0. It failed with the row lock removed. CI skips this test, because the `memory-postgres` job lists its files by name.
- Red controls: each guard of the phase had a mutant that made a test fail.
- Left to CI: the full suites (jobs `memory`, `memory-postgres`, `embedder`, the wheel jobs and the benchmark jobs).

Test gate: targeted (32 tests), full suite left to the MR pipeline

Reason: the project declares `Test gate: targeted` and a CI pipeline.

The selector returned exit 1 for `memory/memtrunk_memory/repositories/principal_tombstone.py`. The job `memory` covers it. `.github/workflows/ci.yml` line 4 is `pull_request:` with no path filter. Line 16 is `memory:`. The step "Tests (SQLite)" runs `python -m pytest -n "${PYTEST_WORKERS:-auto}" --dist=worksteal -p no:cacheprovider -q`. The final review checked this quote.

Chosen test files in `memory/tests/`:

`test_agent_recall_consent.py`, `test_agent_recall_isolation.py`, `test_agent_reports_replay_consent.py`, `test_archive_export.py`, `test_deep_scope_answers.py`, `test_direct_write_switch.py`, `test_enrichment_backlog_cursor_races.py`, `test_enrichment_memory_off.py`, `test_extension_registration_and_erasure.py`, `test_extension_selection_seam.py`, `test_held_digest_mining.py`, `test_keep_place_retention.py`, `test_ledger_erase_forms.py`, `test_linked_recall.py`, `test_linked_sets.py`, `test_live_sessions_content_settings.py`, `test_memory_admin_layers.py`, `test_memory_archive_batch.py`, `test_memory_archive_sweep.py`, `test_memory_hard_off.py`, `test_memory_injection_query_erasure.py`, `test_memory_recall_query_capture.py`, `test_principal_and_purge_erasure.py`, `test_principal_delete_memory_off.py`, `test_principal_delete_memory_off_pg.py`, `test_project_pool_guards.py`, `test_project_pool_keys.py`, `test_send_gate_dedup_sweep.py`, `test_share_needs_organization.py`, `test_share_scope.py`, `test_stored_place_erase.py`, `test_sweep_scopes.py`

**Fixed entry evidence**
- The new tests ran against the `principals.py` of `origin/develop`. The held-text cases failed, because the turn text reached the fake embedder. The final review repeated this check.

**Reviews**
- The phase review: APPROVED.
- The final whole-task review: APPROVED.
- A check of the later docstring fix: APPROVED.

Revision cycles: 0

Reflection rows written: 0

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A delete opens the duplicate sweep for a user with only an admin Deep forbid | bug | MEDIUM | guarded | `memory/memtrunk_memory/repositories/principals.py:177` | ghcp-dedupe-5664e5d691b9 | https://github.com/pythonlessons/memtrunk/issues/295 |
| A delete releases the turns of opted-out projects | bug | MEDIUM | guarded | `memory/memtrunk_memory/repositories/principals.py:175` | ghcp-dedupe-808510b4d0f2 | https://github.com/pythonlessons/memtrunk/issues/296 |
| A delete and a switch push at the same moment lose the closed row | bug | MEDIUM | guarded | `memory/memtrunk_memory/repositories/principal_tombstone.py` | none | fixed in this run |
| No test covered a prune of more than one batch | debt | LOW | agent-ok | `memory/memtrunk_memory/repositories/principals.py` | none | fixed in this run |
| The documentation did not name the effect on the decay scan and the prune docstring did not name the kept row | debt | LOW | agent-ok | `memory/README.md` | none | fixed in this run |
| The PostgreSQL job does not run the new lock test | debt | LOW | guarded | `.github/workflows/ci.yml:122` | none | not filed: low risk |
| A push that creates a new off row during the drop can lose that row, for a user with no earlier row | debt | LOW | agent-ok | `memory/memtrunk_memory/repositories/principal_tombstone.py` | none | not filed: low risk |
| A delete between the gate read and the request still sends that one request | debt | LOW | agent-ok | `memory/memtrunk_memory/ingestion/job_send_scope.py:69` | none | not filed: low risk |
| Users deleted before this change have no closed row | debt | LOW | agent-ok | `memory/memtrunk_memory/repositories/principals.py` | none | not filed: low risk |

**Lesson candidates (not written to the lessons file in an unattended run)**
- A missing principal row counts as "not off". A delete of a row that holds a deny state must keep that state.

**Skill candidate:** none.

**Left on the machine:** the task worktree stays until the pull request is merged. The merge step removes it.
