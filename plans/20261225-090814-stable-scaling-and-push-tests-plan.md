## Plan: Stable scaling tests and a push test that can fail

The linear time test of the scrub must not fail because of one slow measurement. The no-endpoint push test must fail when an endpoint is configured. Both changes are in tests only, unless a measurement shows a real cost in the scrub.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/198
**Batch:** https://github.com/pythonlessons/memtrunk/issues/198, https://github.com/pythonlessons/memtrunk/issues/201
**Worktree:** `.claude/worktrees/stable-scaling-and-push-tests` (relative to the primary checkout)
**Branch:** `fix/stable-scaling-and-push-tests`

**Autonomy:** L3 (unattended policy `on`, `CLAUDE.md:20`)

**Finding at plan time.** Issue 201 names `memory/tests/_cpu_ratio.py`. The failing case does not use that file. It uses `scaling_measure` in `memory/tests/test_text_scrub_shapes.py`. The fix covers both timing helpers.

**Phases (1)**

1. **Phase 1: Stabilize the scaling measurement and repair the push test**
    - **Objective:** A high ratio gets more repeats before the test fails. The no-endpoint push test can fail.
    - **Risk:** LOW
    - **Files-touched:**
        - `memory/tests/_cpu_ratio.py` (52 lines)
        - `memory/tests/test_text_scrub_shapes.py` (737 lines, it must not grow)
        - `memory/tests/test_cpu_ratio.py` (new)
        - `memory/tests/test_reranker_switch_push.py` (355 lines)
        - `CHANGELOG.md`
    - **Consumers of the changed helpers:**
        - `memory/tests/test_content_filters.py`
        - `memory/tests/test_skill_load_blocks.py`
        - `memory/tests/test_text_scrub_escapes.py`
        - `memory/tests/test_text_scrub_tokens.py` (do not edit, its name matches a protected path)
        - `memory/tests/test_memory_query_construction.py`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - A table holds the ratio of each scaling case at three or more sizes. It states if `key-behind-escapes` is linear.
        - A test of the helper shows that quadratic work still fails. The limit of 8.0 does not change.
        - `test_escapes_scale_linearly[key-behind-escapes]` passes 50 times in a row while another process uses each processor core.
        - `test_no_endpoint_means_no_push_of_any_kind` fails when an endpoint is configured.
    - **Tests to Write:** helper tests in `memory/tests/test_cpu_ratio.py`. No new push test.
    - **Steps:**
        1. Measure each scaling case at three or more sizes on a quiet machine.
        2. If a case shows a real cost in the scrub, stop and report. Do not edit the scrub.
        3. Add the helper tests first. Then add the extra repeats in one shared place.
        4. Add one mutant check for each guard of the new retry code.
        5. Add a catch-all route to the push test. Prove that the test now fails with one endpoint.
        6. Add the entries under `### Fixed` in `## [Unreleased]` of `CHANGELOG.md`.
        7. Run the targeted tests, `ruff` and `mypy`.

**Risks/Followups**
- A scaling test with its own timer outside the two helpers stays as it is. Atlas records each one and files it.
