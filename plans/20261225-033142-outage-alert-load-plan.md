## Plan: Model load in the embedder outage alert

The outage alert will name a running model load. The project will also state how a long first load is treated, and tests will pin it.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/160
**Batch:** https://github.com/pythonlessons/memtrunk/issues/158, https://github.com/pythonlessons/memtrunk/issues/160
**Worktree:** `.claude/worktrees/outage-alert-load`
**Branch:** fix/outage-alert-load

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Test gate:** targeted. **Batch risk:** LOW. **Batch autonomy:** guarded (#158).

**Assumptions:**
- #158: a long first load stays an outage. The embedder gives no answer during that load, so memory cannot tell it from a stopped process. Embed requests also fail during that time.
- #158: the alert rule does not change. An operator with a slow first load raises `embedderHealthMinConsecutiveFailures`. A recovery event follows when the load ends.
- #160: the alert adds one sentence when the probe reports `embedderState` `loading`. The title, the metadata and the claim logic do not change.

**Rejected options for #158:**
- The embedder answers `/healthz` during the first load. This changes the fail-at-startup design and the start order of the containers. It is larger than this issue.
- Memory gives every probe without an answer the load limit of ten checks. This delays the alert for a stopped embedder.

**Phases 1**
1. **Phase 1: Alert text and first-load statement**
    - **Objective:** Resolve both issues with one change.
    - **Risk:** LOW
    - **Files-touched:**
        - `memory/memtrunk_memory/observability/embedder_health_alert.py` (153 lines)
        - `memory/tests/test_embedder_health_load_state.py` (138 lines)
        - `embedder/tests/test_first_load.py` (new, only if no test pins this fact today)
        - `embedder/README.md`
        - `CHANGELOG.md`
    - **Parallel-safe:** no (one phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The alert message of a `loading` probe states that a model load still runs. A test fails without the sentence.
        - The alert message of every other state does not hold that sentence. A test pins this.
        - A first load is stated in the module docstring and in `embedder/README.md`: it counts as an outage, and the alert fires at the knob value.
        - A test pins that a probe with no answer alerts at the knob value and that a recovery event follows.
        - A test pins that the embedder accepts no request before the first load ends.
        - CHECK: `python -m pytest -q -p no:cacheprovider tests/test_embedder_health_load_state.py tests/test_embedder_health_alert.py` in `memory/` with `MEMTRUNK_MEMORY_EXTENSIONS=off`
        - EXPECT: exit status 0
    - **Tests to Write:**
        - `test_an_alert_during_a_load_says_that_the_load_runs`
        - `test_an_alert_outside_a_load_does_not_name_a_load`
        - `test_a_first_load_without_an_answer_alerts_at_the_knob_value_then_recovers`
        - `test_startup_accepts_no_request_before_the_first_load_ends`
    - **Steps:**
        1. Write the failing tests.
        2. Add the sentence to the alert message and update the module docstring.
        3. Add the first-load statement to `embedder/README.md`.
        4. Add the CHANGELOG entry under `## [Unreleased]`.
        5. Run the targeted tests, `ruff` and `mypy`.

**Phase 1 outcome**
- Verdict: APPROVED after one revision cycle. The cycle added a `disabled` test case and two README statements.
- Files touched: the five files of the phase. `embedder/tests/test_first_load.py` is new.
- Open issues: a follow-up for the probe of an embedder with provider `none`.
