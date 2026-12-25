## Plan: Cancelled answers and the shared HTTP client

Write a test with a local TLS server that offers HTTP/2. The test shows whether cancelled answers block a later call. If they do, the shared client changes to HTTP/1.1 with connection limits.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/138
**Worktree:** .claude/worktrees/shared-client-cancel-stall
**Branch:** fix/shared-client-cancel-stall

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Phases 1**
1. **Phase 1: Reproduce the stall and fix the shared client**
    - **Objective:** A test proves whether cancelled answers block a later call. The shared client is safe.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `memory/memtrunk_memory/shared/platform/http.py` (55 lines)
        - `memory/tests/test_shared_client_cancel.py` (new)
        - `CHANGELOG.md`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - A test with a local server that offers HTTP/2 and HTTP/1.1 uses `get_http_client()` and cancels answers that still arrive.
        - The test fails on the old client if the fault exists. The report records the failing output.
        - If the fault exists, the shared client uses HTTP/1.1 with a connection limit and an idle limit, and the test passes.
        - If the fault does not exist, the client stays as it is and the test is the proof.
        - Timeouts and retry rules do not change.
    - **Tests to Write:** a later call succeeds after many cancelled answers. The server saw the cancelled calls.
    - **Steps:**
        1. Write the test first and run it on the old client.
        2. Change the client only if the test shows the stall.
        3. Update the module docstring and `CHANGELOG.md`.

**Risks/Followups**
- `memory/pyproject.toml:15` says that the client uses `http2=True`. The file is a protected path, so this run does not edit it.
- `get_single_attempt_client` already uses HTTP/1.1. It is out of scope.
