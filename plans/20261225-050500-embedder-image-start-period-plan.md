## Plan: Align the embedder image start period

Raise the image healthcheck start period of the embedder from 120 to 600 seconds. Add a test that holds the image value and the Compose value equal. Then a plain `docker run` gets the same first-load time as Compose.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/185
**Worktree:** .claude/worktrees/embedder-image-start-period
**Branch:** fix/embedder-image-start-period

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Assumptions**
- The issue allows two outcomes. This plan makes the two values agree, because no reason supports the lower image value.
- `embedder/Dockerfile` matches the protected glob `Dockerfile*`. The run opens a PR and does not merge it.

**Phases 1**
1. **Phase 1: Raise the image start period**
    - **Objective:** The image healthcheck and the Compose healthcheck give the same start period.
    - **Risk:** LOW
    - **Files-touched:**
        - `embedder/Dockerfile` (85 lines)
        - `memory/tests/test_service_cli.py` (434 lines before the change)
        - `CHANGELOG.md`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The image healthcheck of the embedder has `--start-period=600s`.
          CHECK: `grep -c -- '--start-period=600s' embedder/Dockerfile` (cwd: worktree root)
          EXPECT: `1`
        - A test fails when the image value differs from the Compose value.
          CHECK: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_service_cli.py` with `MEMTRUNK_MEMORY_EXTENSIONS=off` (cwd: `memory/`)
          EXPECT: exit 0
        - `CHANGELOG.md` has one new entry under `## [Unreleased]`, `### Fixed`. It names the new value and the later report of a failed load.
        - No other healthcheck setting changes.
    - **Tests to Write:** one test that compares the image value with the Compose value
    - **Steps:**
        1. Write the test and see it fail.
        2. Change the image value and see the test pass.
        3. Add the changelog entry and run lint.

**Risks/Followups**
- Nobody ran a long first load with plain `docker run`. This run does not run it.
- A failed load in a plain container now shows as unhealthy later, as it does under Compose.
