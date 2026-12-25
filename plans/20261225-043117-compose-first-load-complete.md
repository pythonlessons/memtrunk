## Plan Complete: Allow a long first model load in Compose

A first model load of up to about 10 minutes no longer fails the first `docker compose up`. The embedder healthcheck now has a start period of 600 seconds, and the self-hosting page states the allowance. The run opened a PR and did not merge it.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/166
**PR:** https://github.com/pythonlessons/memtrunk/pull/184

**Phases Completed:** 1 of 1
1. Phase 1: Longer start period and stated allowance

**All Files Created/Modified:**
- `docker-compose.yml`
- `docs/self-hosting.md`
- `memory/tests/test_service_cli.py`
- `CHANGELOG.md`
- the task plan and this report

**Cause**
- The embedder loads its models before it listens, so every probe fails during the load.
- With a start period of 120 seconds, Compose gave up after about 170 seconds.

**Verification**
- Stub reproduction with a 180 second load. The old healthcheck failed at 163.5 seconds, and 166 seconds in the review run.
- The new healthcheck passed at 183.8 seconds, and 183 seconds in the review run.
- A failed load that leaves the process running was reported after 642.9 seconds.
- The stubs do not time a real model download.
- The phase review and the final review returned APPROVED.
- All 11 CI checks of the PR passed.

**Test Coverage:**
- Total tests written: 1
- `memory/` full suite on the tree merged with `develop`: 16082 passed, 469 skipped.
- `embedder/` full suite: 381 passed, 5 skipped.
- ruff and mypy: clean.

Test gate: full (fallback: uncovered file `docker-compose.yml`)

**Merge**
- The protected-path check exited 1 and named `docker-compose.yml`.
- The owner reviews and merges the PR.
- `develop` got a new merge after the last sync. The host still reported the PR as mergeable.

**Trade-off**
- A broken load that does not stop the process is now reported later. It takes about 11 minutes, not about 3.

**Knowledge base:** no update. The repository keeps no knowledge base folder.

**Lesson candidate (not saved, because the run is unattended)**
- The local test selection does not cover `docker-compose.yml`. A change to it needs both full suites, about 25 minutes with 2 workers.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Embedder image: its healthcheck start period is still 120 seconds | debt | LOW | guarded | `embedder/Dockerfile:81` | ghcp-dedupe-e6915e827776 | https://github.com/pythonlessons/memtrunk/issues/185 |
| Self-hosting page: no next step when the embedder stays unhealthy with no error | doc | LOW | guarded | `docs/self-hosting.md:168` | ghcp-dedupe-4b8a7474d532 | https://github.com/pythonlessons/memtrunk/issues/187 |
