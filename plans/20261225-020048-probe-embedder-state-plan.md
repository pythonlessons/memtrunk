## Plan: Pass embedderState through the embedder health probe

The memory health probe will return `embedderState` from the embedder. A running model load will delay the outage alert for a bounded number of checks. A probe with state `failed` still alerts at the knob value. A retry that runs reports `loading`, so it can delay the alert.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/108
**Worktree:** `.claude/worktrees/probe-embedder-state`
**Branch:** fix/probe-embedder-state

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Assumptions:**
- `status` keeps its values. A running load stays `unhealthy`, so the router still skips that endpoint.
- A running load alerts after `max(embedderHealthMinConsecutiveFailures, 10)` unhealthy checks in a row. The limit stops a hung load from staying silent forever.
- The state is not stored in the `embedder_health` table. A stored column needs a migration, and the issue does not ask for it.
- The console connection test keeps its response shape. The issue scope is the probe and its alert.

**Phases**
1. **Phase 1: Probe state and alert rule**
    - **Objective:** The probe result holds the load state. The alert treats a running load in a stated way.
    - **Risk:** LOW
    - **Files-touched:**
      `memory/memtrunk_memory/clients/embedder_client.py`
      `memory/memtrunk_memory/observability/embedder_health_alert.py`
      `memory/memtrunk_memory/service_workers.py`
      `memory/tests/test_embedder_health_load_state.py`
      `CHANGELOG.md`
    - **Parallel-safe:** no (single phase)
    - **Leaves system working:** YES
    - **File size:** `embedder_client.py` has 1242 lines, so it must not grow. The two equal "no answer" result blocks of the probe become one helper. `test_embedder_health_alert.py` has 558 lines, so the new tests go in a new file.
    - **Acceptance criteria:**
      - The probe result holds `embedderState`. The value is None for an older embedder, for a failed request and for no URL.
      - The other probe keys keep their names and meaning.
      - A `loading` probe records no alert below the grace limit. It records one alert at the limit.
      - A `failed` probe and a probe with no state alert at the knob value, as before.
      - A load that ends before the limit records no alert and no recovery.
      - CHECK: `wc -l < memory/memtrunk_memory/clients/embedder_client.py` (workspace root)
        EXPECT: 1242 or less
      - CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest tests/test_embedder_health_load_state.py tests/test_embedder_health_alert.py tests/test_reranker_switch_push.py -p no:cacheprovider -q` (cwd `memory/`)
        EXPECT: exit 0
    - **Tests to Write:** probe state per answer, loading below the limit, loading at the limit, failed after loading, older embedder, knob above the limit, load that ends early.
    - **Steps:** Write the failing tests. Add the probe key and the alert rule. Pass the state from the sampler. Add the changelog entry. Run tests, ruff and mypy.

**Risks/Followups**
- The alert message does not name the load state.

## Phase outcomes
- Phase 1: APPROVED. Four source and test files and `CHANGELOG.md` changed.
- Final whole-task review: APPROVED. One wording point in this plan is fixed.
- Targeted tests on the final tree: 1531 passed, 57 skipped. `ruff check` and `mypy` passed.

## Open Issues
- The first load at embedder startup can still raise an outage alert, because `/healthz` does not answer until it ends.
- The probe can raise an error on a `/healthz` answer that is JSON but not an object. This is older than this task.
