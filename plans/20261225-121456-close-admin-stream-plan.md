## Plan: Close the admin stream source when the client leaves

The admin stream response does not close its source when the client leaves. A new response class closes the source and runs `release` inside the request.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/199
**Worktree:** `.claude/worktrees/close-admin-stream`
**Branch:** `fix/close-admin-stream`

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Assumptions**
- The fix covers both stream operations (`embedder.logs_stream` and `archive.export`), because one response serves both.
- The fix covers ASGI spec 2.3 (uvicorn 0.49) and spec 2.4 (send raises `OSError`).

**Phases 1**
1. **Phase 1: Close the stream source inside the request**
    - **Objective:** The source generator is closed and `release` ran before the request ends.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `memory/memtrunk_memory/closing_stream.py` (new)
        - `memory/memtrunk_memory/app.py` (616 lines, the change must shrink it)
        - `memory/tests/test_admin_stream_close.py` (new)
        - `CHANGELOG.md`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - A test starts the admin stream, reads one part and leaves. The source generator is closed before the request ends. This also holds when the client disconnects while the service waits for the next row.
        - A stream that ends normally gives the same bytes and headers as before.
        - The other responses of the service do not change. Only the stream branch of `_admin_endpoint` changes.
        - `release` runs when the response ends, on a normal end and on each way out.
        - CHECK: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_admin_stream_close.py` (cwd `memory/`). EXPECT: exit 0.
        - CHECK: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_service_app.py` (cwd `memory/`). EXPECT: exit 0.
        - CHECK: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_archive_export.py` (cwd `memory/`). EXPECT: exit 0.
        - CHECK: `.venv/bin/ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` (cwd `memory/`). EXPECT: exit 0.
        - CHECK: `.venv/bin/python -m mypy memtrunk_memory ../memtrunk_launcher` (cwd `memory/`). EXPECT: exit 0.
    - **Tests to Write:** test-first. The leave-while-the-source-is-paused tests must fail on the old code.
    - **Steps:**
        1. Write the tests and see the failure on the old code.
        2. Add the response class and use it in the stream branch.
        3. Add the changelog entry under `## [Unreleased]`.
        4. Run the checks.

**Risks/Followups**
- A source that awaits in its own cleanup can be cancelled again when the client leaves during a wait (spec 2.3). The two current sources protect their own close. Phase 1 checks the embedder log source against a real loopback server.

**Phase outcome**
- Phase 1 review: APPROVED. Final review of the whole diff: APPROVED.
- The selector reported `memory/memtrunk_memory/closing_stream.py` as uncovered. The run used the full memory suite.
- The change also adds the new module to the web framework allowlist in `memory/tests/test_package_self_contained.py`. A contract test requires it.
- Open issue: from ASGI spec 2.4, a source that waits for data does not see a disconnect.
