## Plan Complete: Disabled embedder alert and reset tests

An embedder with provider `none` no longer raises an outage alert. Two new tests fail when a reset call is removed from `reset_model_singletons`.

**Pull request:** https://github.com/pythonlessons/memtrunk/pull/208

**Issues:**
- https://github.com/pythonlessons/memtrunk/issues/165
- https://github.com/pythonlessons/memtrunk/issues/173

**Phases Completed:** 1 of 1
1. ✅ Phase 1: Disabled load state and reset coverage

**All Files Created/Modified:**
- `memory/memtrunk_memory/service_workers.py`
- `memory/memtrunk_memory/observability/embedder_health_alert.py`
- `memory/tests/test_embedder_health_load_state.py`
- `memory/tests/test_embedder_reset.py` (new)
- `embedder/README.md`
- `CHANGELOG.md`

**Behavior:**
- The health sampler counts zero failures for a probe with `embedderState` `disabled`.
- The probe status stays `unhealthy`. The router and the console connection test read it.
- An embedder service older than 1.13.0 sends no `embedderState`. It still raises an alert.
- If an alert went out before the operator disabled the embedder, no recovery event goes out while it stays disabled.

**Reviews:**
- Phase review: APPROVED. One MINOR finding on the `CHANGELOG.md` entry, fixed before the commit.
- Final whole-task review: APPROVED.

**Test Coverage:**
- Total tests written: 4
- The selected tests passed (234 tests). `ruff check` and `mypy` passed.
- Both new alert tests failed before the fix.
- Each reset test failed when its reset call was removed.

Test gate: targeted (8 tests), full suite left to the MR pipeline

Chosen tests, all in `memory/tests/`:
- `test_embedder_health_alert.py`
- `test_embedder_health_load_state.py`
- `test_embedder_reset.py`
- `test_injection_event_sweep.py`
- `test_memory_injection_query_erasure.py`
- `test_memory_injection_query_isolation.py`
- `test_reranker_switch_push.py`
- `test_service_app.py`

Reason: the project declares `Test gate: targeted` and a CI pipeline. The selection tool covered the diff and the test that issue 165 names.

**Docs:** `embedder/README.md` and `CHANGELOG.md` hold the change. No other documentation update applies.

**Lessons and skills:** no durable lesson candidate and no skill candidate.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Memory console shows a disabled embedder as unhealthy | debt | LOW | guarded | `memory/memtrunk_memory/clients/embedder_control.py:77` | ghcp-dedupe-053e293fb9d6 | https://github.com/pythonlessons/memtrunk/issues/209 |
