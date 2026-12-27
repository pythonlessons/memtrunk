## Plan Complete: Complete a job only under its claim

A worker that lost its claim on a consolidation job no longer completes it. The digest transaction rolls back, so no second digest is stored. The pull request is https://github.com/pythonlessons/memtrunk/pull/270.

**Phases Completed:** 1 of 1
1. Phase 1: Claim check in `complete`

**All Files Created/Modified:**
- `memory/memtrunk_memory/repositories/consolidation_jobs.py`
- `memory/memtrunk_memory/repositories/consolidation_progress.py`
- `memory/memtrunk_memory/ingestion/consolidation.py`
- `memory/memtrunk_memory/ingestion/item_progress.py`
- `memory/tests/claim_support.py` (new)
- `memory/tests/test_claim_lease_races.py`
- `memory/tests/test_claim_owner.py`
- `memory/tests/test_consolidation_statement_timeout_pg.py`
- `memory/tests/test_digest_content_scrub.py`
- `memory/tests/test_digest_queue_pg.py`
- `memory/tests/test_entity_orphan_cleanup.py`
- `memory/tests/test_memory_fact_quality.py`
- `CHANGELOG.md`

**Key Functions/Classes Added:**
- `ClaimLost`
- `complete` now takes the claimed job

**Behavior to know**
- A claim also counts as lost when the queue took it back and no second worker claimed the job yet. The job then runs again with a new paid call.

**Test Coverage:**
- A two-worker case runs on SQLite, and on PostgreSQL through `test_advisory_lock_pg.py`.
- Red controls: the new cases failed with a filter by id only, without the raise and without the handler in the worker.
- Run on the final tree, in `memory/`:
    - `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`: passed, exit 0.
    - `python -m mypy memtrunk_memory ../memtrunk_launcher`: no issues, exit 0.
    - `python -m pytest <selected files> -n 2 --dist=worksteal -p no:cacheprovider -q` with `MEMTRUNK_MEMORY_EXTENSIONS=off`: 1808 passed, 252 skipped, exit 0.
    - `python -m pytest tests/test_digest_queue_pg.py -q -p no:cacheprovider -rs` on PostgreSQL 16: 9 passed, exit 0. CI does not run this file.
- Left to CI: the full SQLite suite (job `memory`) and the PostgreSQL files (job `memory (PostgreSQL)`).

Test gate: targeted (58 tests), full suite left to the MR pipeline
- The tests are the files that `scripts/targeted-tests.py select` chose against `origin/develop`. They cover the job queue, the consolidation worker and the changed test modules.
- The selector reported no test for `memory/memtrunk_memory/repositories/consolidation_progress.py` (exit 1). The CI job `memory` covers it: `.github/workflows/ci.yml:62` runs `python -m pytest -n "${PYTEST_WORKERS:-auto}" --dist=worksteal -p no:cacheprovider -q`. The final review checked this quote.

**Fixed entry evidence**
- `git show origin/develop:memory/memtrunk_memory/repositories/consolidation_jobs.py` shows the fault at line 347: `update(ConsolidationJob).where(ConsolidationJob.id == job_id)`.

**Review**
- The phase review approved, with MINOR findings.
- The final review approved, with no findings.

**Run notes**
- PostgreSQL tests ran in throwaway containers that the run started and removed.
- One agent wrote one empty scratch file outside the temp folder of the run, against the run limits. It removed the file.
- Lessons candidate: none. Skill candidate: none.

Revision cycles: 0

Reflection rows written: 0

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| The release of own claims can free a job that another tick still digests | bug | MEDIUM | guarded | `memory/memtrunk_memory/hooks_cli.py:1166` | ghcp-dedupe-01404f9646db | https://github.com/pythonlessons/memtrunk/issues/271 |
| CI does not run the PostgreSQL tests of the digest queue | debt | LOW | guarded | `.github/workflows/ci.yml:122` | `.github/workflows/ci.yml` | not filed: already open as https://github.com/pythonlessons/memtrunk/issues/230 |
| A lost claim can still pay for a second model call | debt | LOW | guarded | `memory/memtrunk_memory/ingestion/early_digest.py:161` | `memory/memtrunk_memory/ingestion/early_digest.py` | not filed: low risk |
| A job that waits long in a batch can lose its claim after its paid call | debt | LOW | guarded | `memory/memtrunk_memory/repositories/consolidation_jobs.py:568` | `memory/memtrunk_memory/repositories/consolidation_jobs.py` | not filed: low risk |
| Two import lines take names from one module | debt | LOW | agent-ok | `memory/memtrunk_memory/repositories/consolidation_jobs.py:103` | `memory/memtrunk_memory/repositories/consolidation_jobs.py` | not filed: low risk |
| Stale claim comment, vague variable name and a missing docstring fact | doc | LOW | agent-ok | `memory/memtrunk_memory/ingestion/item_progress.py:22` | `memory/memtrunk_memory/ingestion/item_progress.py` | fixed in this run |
