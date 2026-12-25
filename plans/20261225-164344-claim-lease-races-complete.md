## Plan Complete: Fix two claim races of the consolidation queue

A worker that lost its claim can no longer write the heartbeat of the job. The stale claim reaper now frees a job only when its claim is still stale at the update.

**Pull request:** https://github.com/pythonlessons/memtrunk/pull/233
**Issues:**
- https://github.com/pythonlessons/memtrunk/issues/228
- https://github.com/pythonlessons/memtrunk/issues/229

**Phases completed:** 1 of 1

**Files created or changed:**
- `memory/memtrunk_memory/repositories/consolidation_progress.py` (new)
- `memory/memtrunk_memory/repositories/consolidation_jobs.py`
- `memory/memtrunk_memory/ingestion/consolidation.py`
- `memory/memtrunk_memory/ingestion/item_progress.py`
- `memory/memtrunk_memory/shared/models.py`
- `memory/tests/test_claim_lease_races.py` (new)
- `memory/tests/test_advisory_lock_pg.py`
- `CHANGELOG.md`

**Key changes:**
- `upsert_progress` takes the claimed job and writes only for that claim.
- `reclaim_stale_claimed` locks the stale rows with `FOR UPDATE SKIP LOCKED` and checks `stale` again at the update.
- `_own_claim` has one definition, in `consolidation_progress.py`.

**Reviews:**
- Phase review: APPROVED with three MINOR findings. All three were fixed.
- Final review of the integrated diff: APPROVED.

**Tests:**
- Full `memory/` suite in eight chunks with two workers each: 17766 passed, 635 skipped.
- `embedder/` suite: 391 passed, 5 skipped.
- `ruff check` and `mypy`: passed.
- PostgreSQL 16, local: the advisory lock, statement timeout and digest queue files passed.

Test gate: full (fallback: uncovered file `memory/memtrunk_memory/repositories/consolidation_progress.py`)

The test run used commit `7586dfb`. A later commit changed only `CHANGELOG.md` and the plan file. The docs tests passed on it.

**Not verified:**
- No run with two real service instances.
- On PostgreSQL, no test covers a heartbeat that commits between the reaper snapshot and its lock. The SQLite tests cover the `stale` check.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| The release of own claims can delete the progress row of a new claim | bug | LOW | guarded | `memory/memtrunk_memory/repositories/consolidation_jobs.py:660` | ghcp-dedupe-2ea6b61590b7 | https://github.com/pythonlessons/memtrunk/issues/234 |
| A skipped heartbeat is silent and not retried before the next write interval | debt | LOW | guarded | `memory/memtrunk_memory/repositories/consolidation_progress.py:73` | ghcp-dedupe-dde0040eba91 | https://github.com/pythonlessons/memtrunk/issues/235 |
| A replaced worker can mark a new claim as done | bug | LOW | guarded | `memory/memtrunk_memory/repositories/consolidation_jobs.py:343` | `memory/memtrunk_memory/repositories/consolidation_jobs.py` | not filed: already tracked in https://github.com/pythonlessons/memtrunk/issues/225 |
| An erase or purge can leave a progress row until the prune | debt | LOW | guarded | `memory/memtrunk_memory/repositories/session_erasure.py:313` | `memory/memtrunk_memory/repositories/session_erasure.py` | not filed: the prune removes the row |

**Knowledge base updates:** none. The project has no knowledge base folder.

**Lessons candidate:** `memory/tests/test_digest_queue_pg.py` does not run in CI. Issue https://github.com/pythonlessons/memtrunk/issues/230 tracks it.

**Skill candidate:** none.
