## Plan Complete: Keep a claim with its owner and skip held digests

**Issue:** https://github.com/pythonlessons/memtrunk/issues/203
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/222

Both findings of the issue are fixed.

- `release` and `fail` change a job only when the claim matches `claimedBy` and `claimedAt`.
- The mining stage pages past digests that a closed switch holds back. Those digests stay unmarked.

**Phases Completed:** 1 of 1. The phase review and the final review ended APPROVED.

**What to know**

- `claimedBy` alone is not enough, because two ticks of one process share it.
- For code that imports the package, `release` and `fail` take the claimed job dict in place of the job id.
- A failed Deep memory switch read holds the digests of that user back for the rest of the call.
- `uncapped_digests` has the new name `minable_digests`.
- No migration and no new setting.

**Files changed**

- `memory/memtrunk_memory/repositories/consolidation_jobs.py`
- `memory/memtrunk_memory/repositories/session_memory.py`
- `memory/memtrunk_memory/ingestion/consolidation.py`
- `memory/memtrunk_memory/ingestion/mining_spend.py`
- `memory/memtrunk_memory/ingestion/item_progress.py` (comment only)
- `memory/memtrunk_memory/shared/models.py` (comment only)
- `memory/tests/test_claim_owner.py` (new)
- `memory/tests/test_held_digest_mining.py` (new)
- `memory/tests/test_dead_revive.py`
- `memory/tests/test_consolidation_statement_timeout_pg.py`
- `memory/tests/test_digest_queue_pg.py`
- `CHANGELOG.md`

**Test results**

- Full memory suite in six chunks, on the last local merge of `develop`: 17742 passed, 628 skipped.
- PostgreSQL files of CI plus `test_digest_queue_pg.py`, on a local PostgreSQL 16: 494 passed.
- `ruff check` and `mypy`: passed.
- Each new guard has a negative control.
- The final review saw `develop` with pull request 188. Later merges of `develop` changed none of the fix logic by hand. Only `CHANGELOG.md` had conflicts.

Test gate: full (fallback: uncovered file `memory/memtrunk_memory/ingestion/item_progress.py`)

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A late heartbeat of an old worker can overwrite the heartbeat of a new claim | bug | LOW | guarded | `memory/memtrunk_memory/repositories/consolidation_jobs.py:521` | ghcp-dedupe-4e97be0e3d52 | https://github.com/pythonlessons/memtrunk/issues/228 |
| The stale claim reaper can free a claim that was made after its read | bug | LOW | guarded | `memory/memtrunk_memory/repositories/consolidation_jobs.py:618` | ghcp-dedupe-603f70f45861 | https://github.com/pythonlessons/memtrunk/issues/229 |
| CI does not run the PostgreSQL tests of the digest queue | debt | LOW | guarded | `.github/workflows/ci.yml:122` | ghcp-dedupe-371ec851fead | https://github.com/pythonlessons/memtrunk/issues/230 |
| A worker that lost its claim can mark the claim of another worker as done | bug | LOW | guarded | `memory/memtrunk_memory/repositories/consolidation_jobs.py:300` | ghcp-dedupe-ee0993e656a6 | not filed: already open as https://github.com/pythonlessons/memtrunk/issues/225 |
| The mining stage can read all held digests again in each tick | debt | LOW | guarded | `memory/memtrunk_memory/ingestion/mining_spend.py:82` | ghcp-dedupe-9616d208f0b4 | not filed: already open as https://github.com/pythonlessons/memtrunk/issues/226 |
| The mining cap check also runs for users whose digests are all held | debt | LOW | guarded | `memory/memtrunk_memory/ingestion/mining_spend.py:110` | `memory/memtrunk_memory/ingestion/mining_spend.py` | not filed: small cost in the scope of issue 226 |

**Lessons candidates (not saved, unattended run)**

- `claimedBy` holds one value for each process, not for each claim.
- The `after` cursor and the digest queue file have no CI coverage on PostgreSQL.
