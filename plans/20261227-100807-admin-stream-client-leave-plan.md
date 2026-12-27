## Plan: End the admin stream when the client leaves (ASGI 2.4)

From ASGI spec 2.4, `ClosingStreamingResponse` will listen for the disconnect while it streams. A failed send will end the response without a server error log. The change is in `closing_stream.py`. Revision 1 also changes `archive_export.py`.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/218
**Worktree:** `.claude/worktrees/admin-stream-client-leave`
**Branch:** fix/admin-stream-client-leave

**Autonomy:** L3 (unattended policy on, CLAUDE.md:25)

**Assumptions**
- Acceptance criterion 3 is literal. The new path applies from spec 2.4 only. Below 2.4 the code path stays as it is.
- Spec 2.4 defines `OSError` from `send` as the disconnect signal. Below 2.4 an `OSError` from `send` stays a server error.
- The telemetry middleware needs no change, because no disconnect error reaches it.
- The embedder log stream is not in the scope. The issue names the memory service only.

- The phase review found that the new cancel can leak a database connection in the archive export. The fix shields the session block in `memory/memtrunk_memory/admin/archive_export.py`.
- That shield also applies below spec 2.4, where the leak exists on the integration branch. The stream output does not change there.

**Revision 1 (files added to the phase)**
- `memory/memtrunk_memory/admin/archive_export.py` (182 lines before the change)
- `memory/tests/test_admin_stream_export_leave.py` (new)

**Research facts** (from the research run on the unchanged integration branch)
- Under spec 2.4, a waiting source stayed open for 1 s and nothing called `receive`.
- Under spec 2.4, a failed send raised `ClientDisconnect` and the telemetry middleware logged status 500.
- uvicorn 0.49.0 declares spec 2.3, so the tests force the 2.4 scope.

**Phases 1**
1. **Phase 1: Listen for the disconnect from spec 2.4**
    - **Objective:** A client that leaves ends the stream, closes the source and leaves no server error log.
    - **Risk:** MEDIUM
    - **Files-touched:**
      `memory/memtrunk_memory/closing_stream.py` (42 lines)
      `memory/tests/test_admin_stream_close.py` (348 lines, stays under 500)
      `CHANGELOG.md`
    - **Parallel-safe:** no (only phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - Under ASGI spec 2.4, a client that leaves while the source waits closes the source in a bounded time.
      - A client disconnect during a stream is not logged as a server error.
      - The behaviour under spec 2.3 does not change.
      - An error that the source raises still propagates and is logged.
      - `memory/memtrunk_memory/app.py` does not change.
      - CHECK: `git diff --quiet origin/develop -- memory/memtrunk_memory/app.py` (cwd: the worktree). EXPECT: exit 0.
      - CHECK: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` (cwd: `memory/`). EXPECT: exit 0.
      - CHECK: `python -m mypy memtrunk_memory ../memtrunk_launcher` (cwd: `memory/`). EXPECT: exit 0.
      - CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_admin_stream_close.py` (cwd: `memory/`). EXPECT: exit 0.
    - **Tests to Write:** waiting source under 2.4, stalled send under 2.4, failed send under 2.4 with no error log, failed response start under 2.4, source `OSError` still logged, failed send under 2.3 unchanged, normal end with the same bytes and headers.
    - **Steps:**
        1. Write the failing tests and run them on the unchanged code.
        2. Change `ClosingStreamingResponse`.
        3. Update the two existing tests that state the old behaviour.
        4. Add the changelog entry under `## [Unreleased]`, `### Fixed`.
        5. Run the red controls and the lint gates.

**Phase outcome**
- Phase 1: APPROVED after one revision cycle. The revision added the export shield and its test.
- A leave during an export read now waits for that read to end. On SQLite, nothing caps the time of one read.

**Risks/Followups**
- The design depends on the Starlette branch for specs below 2.4. The 2.4 tests fail if a later Starlette removes it.
- The embedder log stream uses a plain `StreamingResponse` (`embedder/embedder_service/app.py:450`).
- A client that leaves during an upload is logged with status 500 (`memory/memtrunk_memory/app.py:488`).
