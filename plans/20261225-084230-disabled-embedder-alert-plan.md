## Plan: Disabled embedder alert and reset tests

The embedder health sampler stops counting a `disabled` embedder as a failed check. New tests fail when a reset call is removed from `reset_model_singletons`. One phase covers both issues.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/173
**Batch:** https://github.com/pythonlessons/memtrunk/issues/165, https://github.com/pythonlessons/memtrunk/issues/173
**Worktree:** `.claude/worktrees/disabled-embedder-alert`
**Branch:** fix/disabled-embedder-alert

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Assumptions:**
- Provider `none` is a deliberate setup (triage comment on issue 165). A `disabled` embedder raises no outage alert.
- The probe status stays `unhealthy` for a `disabled` embedder. The router and the console connection test read that status.

**Phases (1)**
1. **Phase 1: Disabled load state and reset coverage**
    - **Objective:** Fix issue 165 and add the tests that issue 173 asks for.
    - **Risk:** LOW
    - **Files-touched:**
        - `memory/memtrunk_memory/service_workers.py` (290 lines)
        - `memory/memtrunk_memory/observability/embedder_health_alert.py` (161 lines, docstrings)
        - `memory/tests/test_embedder_health_load_state.py` (203 lines)
        - `memory/tests/test_embedder_reset.py` (new)
        - `embedder/README.md`
        - `CHANGELOG.md`
    - **Parallel-safe:** no (one phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - A probe with `embedderState` `disabled` counts as zero failures and records no alert, for any number of samples.
        - A failed probe after `disabled` samples alerts only at the value of `embedderHealthMinConsecutiveFailures`.
        - A test fails when the `reset_truncation_warning` call is removed from `reset_model_singletons`.
        - A test fails when the `reset_health_cache` call is removed from `reset_model_singletons`.
        - `embedder/README.md` and the alert module docstring state how the alert treats a `disabled` embedder.
        - CHECK: `python -m pytest -p no:cacheprovider -q tests/test_embedder_health_load_state.py tests/test_embedder_health_alert.py tests/test_embedder_reset.py` in `memory/`, with `MEMTRUNK_MEMORY_EXTENSIONS=off`. EXPECT: exit status 0.
    - **Tests to Write:**
        - `test_a_disabled_embedder_never_alerts` (test-first, it must fail before the fix)
        - `test_a_failed_probe_after_disabled_samples_alerts_at_the_knob_value` (test-first)
        - a reset test for the truncation warning
        - a reset test for the health cache
    - **Steps:**
        1. Write the two alert tests and see them fail.
        2. Change the failure count in `_sample_embedders`.
        3. Remove the `disabled` case from `test_an_alert_outside_a_load_does_not_name_a_load`. It asserts the old behavior.
        4. Write the reset tests. Remove each reset call in turn, see the test fail, then restore the call.
        5. Update the docstrings, `embedder/README.md` and `CHANGELOG.md`.

**Risks/Followups**
- The console connection test reports `ok: false` for a `disabled` embedder. `memory/memtrunk_memory/admin/embedder.py:25`
