## Plan: Direct remember respects memory off

The direct remember path reads the project switch only. It will also read the memory switch of the user before it sends text to the embedder.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/290
**Worktree:** `.claude/worktrees/direct-remember-memory-off`
**Branch:** `fix/direct-remember-memory-off`

**Autonomy:** L3 (unattended policy `on`, CLAUDE.md:25)

**Assumptions**
- The code enforces the switch. A documented caller duty is not enough.
- "Memory off" has the same terms as in the enrichment worker (`hard_off_exists`).
- A Deep memory forbid alone does not stop a direct remember. `memory/README.md` says the same for enrichment.
- A refused write stores no row. It uses the error type of the project switch (HTTP 400, MCP tool error).
- A failed read of the switch stops the write.
- With auth off, the path reads no switch.
- Direct capture is out of scope, because it sends no text to a model.

**Phases 1 of 1**
1. **Phase 1: Refuse a direct remember of a user with memory off**
    - **Objective:** A user with memory off gets no embedder request from the direct remember path.
    - **Risk:** MEDIUM. The change is small, has no schema change and only narrows what the service sends.
    - **Files-touched:**
      `memory/memtrunk_memory/ingestion/direct_ingest.py` (352 lines)
      `memory/tests/test_direct_write_switch.py` (85 lines)
      `memory/README.md` (Markdown)
      `docs/upgrading.md` (Markdown)
      `CHANGELOG.md` (Markdown)
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      1. With auth on, each memory-off state refuses a remember with `DirectIngestConsentError`. The embedder gets no call and the store gets no row. This holds with a project and with no project.
      2. A user with only a Deep memory forbid can still remember. The embedder gets one call.
      3. With auth off, the path reads no switch.
      4. A failed read of the switch stops the write before the embedder call.
      5. `remember_durable_memory` has the same refusal.
      6. The documentation states the behavior.
      CHECK: in `memory/`, `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q -n 2 tests/test_direct_write_switch.py tests/test_model_send_census.py tests/test_row_copy_census.py`
      EXPECT: exit status 0 and no failed test.
    - **Tests to Write:** memory off refuses with no send, Deep forbid sends, auth off reads nothing, failed read sends nothing.
    - **Steps:** write the failing tests, add the check at the start of `_remember`, run the targeted tests and red controls, update the documentation, run lint and mypy.

**Risks/Followups**
- A user can turn memory off between the read and the send. The window is one request.

## Phase outcomes
- Phase 1: the phase review ended APPROVED with no finding in the diff. The five planned files changed. Open: direct capture still stores turns of a user with memory off, which is outside this scope.
