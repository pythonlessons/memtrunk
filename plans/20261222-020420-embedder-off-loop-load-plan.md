## Plan: Embedder bearer check and off-loop model load

The bearer check answers 401 for a non-ASCII value. The embedder model never loads on the event loop. One pure-move split comes first, because `app.py` is over 500 lines.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/67
**Batch:** https://github.com/pythonlessons/memtrunk/issues/67, https://github.com/pythonlessons/memtrunk/issues/65
**Worktree:** .claude/worktrees/embedder-off-loop-load
**Branch:** fix/embedder-off-loop-load

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Batch risk:** MEDIUM. **Batch autonomy:** guarded.

**Assumptions:**
- The bearer check encodes both values as UTF-8, like `memory/memtrunk_memory/auth.py`. It does not accept any value that it refused before.
- `/healthz` and `/metrics` report the current state. They do not wait for a load.
- `/embed` waits for the shared load, as it waits for the load today.
- No version bump. The response shapes do not change, and the owner does version bumps.

**Phases 3**

1. **Phase 1: Move the metrics registry to its own module**
    - **Objective:** Move `_MetricsRegistry`, `_prom_escape`, `_DURATION_BUCKETS` and `_PROM_CONTENT_TYPE` to a new module. Change no behavior.
    - **Risk:** LOW
    - **Files-touched:**
      `embedder/embedder_service/app.py` (514 lines today)
      `embedder/embedder_service/prometheus.py` (new)
    - **Parallel-safe:** no, it starts the chain
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - The moved code is identical. `app.py` imports the names that it uses.
      - `app.py` has fewer than 450 lines.
      - CHECK: `.venv/bin/python -m pytest -q` in `embedder/`
      - EXPECT: exit 0, 327 passed and 5 skipped, as before the move.
      - CHECK: `.venv/bin/ruff check embedder_service` in `embedder/`
      - EXPECT: exit 0.
    - **Tests to Write:** none, pure move.

2. **Phase 2: Answer 401 for a non-ASCII bearer value**
    - **Objective:** `_require_token` compares bytes, so a non-ASCII value gives 401 and no traceback.
    - **Risk:** MEDIUM. It is in the bearer check path. The change cannot widen access.
    - **Files-touched:**
      `embedder/embedder_service/app.py`
      `embedder/tests/test_app.py` (185 lines today)
    - **Parallel-safe:** no, depends on phase 1
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - A non-ASCII bearer value returns 401 and the service logs no traceback.
      - A correct ASCII value still passes. A wrong ASCII value still returns 401.
      - A configured non-ASCII value never causes a 500.
      - The comparison stays `hmac.compare_digest`.
      - CHECK: `.venv/bin/python -m pytest -q tests/test_app.py` in `embedder/`
      - EXPECT: exit 0.
    - **Tests to Write:** a test that sends the header as bytes and asserts 401 and no error log. It fails before the fix.

3. **Phase 3: Load the embedder off the event loop**
    - **Objective:** No embedder build or retry runs on the event loop. One shared background load serves all routes.
    - **Risk:** MEDIUM
    - **Files-touched:**
      `embedder/embedder_service/app.py`
      `embedder/tests/test_embedder_load.py` (new)
      `embedder/README.md` (187 lines today)
      `CHANGELOG.md`
      Existing embedder test files only where a test depended on a probe that loads the model
    - **Parallel-safe:** no, depends on phase 2
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - `/healthz` and `/metrics` never wait for a load. They start one shared load when the embedder is not loaded.
      - `/embed` waits for the shared load off the loop. A client disconnect does not cancel the shared load.
      - Only one load task runs at a time.
      - `GET /config`, `/healthz` and `/metrics` answer while a slow load runs.
      - Recovery works: after a failed load and the cooldown, a later request loads the model.
      - An error from the background load reaches the log.
      - The module docstring and `embedder/README.md` match the behavior.
      - `CHANGELOG.md` has a `### Fixed` entry for both issues under `## [Unreleased]`.
      - CHECK: `.venv/bin/python -m pytest -q tests/test_embedder_load.py` in `embedder/`
      - EXPECT: exit 0.
    - **Tests to Write:** slow load does not stall `/config`, `/healthz` and `/metrics`. Concurrent requests share one load. Recovery after a failed load through a probe and through `/embed`. A cancelled waiter leaves the load running.

**Test gate:** targeted. The gates of each phase run locally. The PR pipeline runs the full suite.

**Risks/Followups**
- The reranker load can fill the default executor when many `/rerank` requests wait for it (`embedder/embedder_service/app.py`, `rerank` route). The embedder load shares that executor. This exists today.

## Phase outcomes

- Phase 1: APPROVED. `app.py` went from 514 to 420 lines. `prometheus.py` is new. The embedder suite gave 327 passed and 5 skipped.
- Resume: a later run continued this plan. It did not trust the earlier results.
- Phase 1: a fresh full review returned APPROVED. The moved code is identical. The suite gave 334 passed and 5 skipped with the phase 2 edits.
- Phase 2: APPROVED. Files: `embedder/embedder_service/app.py`, `embedder/tests/test_app.py`. Guard mutants failed the new tests as expected. No open issue.
- Follow-up candidates from phase 2: no startup warning for a non-ASCII configured token. The gateway check in `memory/memtrunk_memory/auth.py` differs for non-ASCII values.
- Phase 3: APPROVED after one revision cycle. Files: `embedder/embedder_service/app.py`, `embedder/tests/test_embedder_load.py`, `embedder/README.md`, `CHANGELOG.md`. The first review found one flaky test, and the fix passed repeated runs under CPU load. The full embedder suite gave 344 passed and 5 skipped.
- Cross-phase note: `/healthz` now answers `degraded` with `embedder: false` while a load runs. No consumer breaks.
- Follow-up candidates from phase 3: the gateway sampler alert after a failed startup load, the single `/healthz` read in `memtrunk_benchmarks/scale_bench.py`, the shared default executor and the log calls from worker threads in `embedder/embedder_service/logging_.py`.
- Final review of the integrated diff: APPROVED. One MINOR test gap went to the follow-up issues.
- Completion report: `plans/20261222-052915-embedder-off-loop-load-complete.md`.
