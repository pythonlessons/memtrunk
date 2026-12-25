## Plan: Make the empty-URL push test able to fail

The test `test_no_embedder_url_means_no_switch_push` registers no route. With a real URL, the unmatched request raises inside the client. The client returns `False`, so the test still passes. The fix adds a catch-all route that answers 200.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/172
**Worktree:** `.claude/worktrees/reranker-push-empty-url`
**Branch:** `test/reranker-push-empty-url`

**Autonomy:** L3 (unattended policy `on`, CLAUDE.md:20)

**Assumptions:**
- The cause in the issue is inferred. Phase 1 confirms it by a run before the fix.
- Issue risk is LOW and the label is `autonomy:agent-ok`.

**Phases 1**
1. **Phase 1: Make the test fail on a non-empty URL**
    - **Objective:** The test fails when the patched embedder URL is not empty.
    - **Risk:** LOW
    - **Files-touched:**
        - `memory/tests/test_reranker_switch_push.py` (355 lines)
        - `CHANGELOG.md`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - With the patched URL `""`, the test passes. CHECK: in `memory/`, `MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_reranker_switch_push.py`. EXPECT: exit 0 and no failure.
        - With a non-empty patched URL, the test fails. Prove it with a temporary edit of the test, then undo the edit.
        - The production code does not change.
    - **Tests to Write:** none new. Change the one test.
    - **Steps:**
        1. Reproduce: set a non-empty URL in the unchanged test and see it pass.
        2. Add the catch-all route and assert that it got no call.
        3. Repeat step 1 and see the test fail. Undo the temporary edit.
        4. Add one entry under `### Fixed` in `## [Unreleased]` of `CHANGELOG.md`.
        5. Run the file and `ruff`.

**Risks/Followups**
- `test_no_endpoint_means_no_push_of_any_kind` in the same file has the same pattern. It is out of scope. Phase 1 checks it and atlas files an issue if the check confirms the gap.
