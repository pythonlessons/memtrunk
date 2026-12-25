## Plan: Next step for an unhealthy embedder with a silent log

The self-hosting page gets a recovery step for an embedder that stays unhealthy while its log shows no error. The change is docs only.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/187
**Worktree:** `.claude/worktrees/selfhost-unhealthy-no-error` (relative to the repository root)
**Branch:** docs/selfhost-unhealthy-no-error

**Autonomy:** L3 (unattended policy `on`, `CLAUDE.md:20`)

**Facts from discovery**
- The embedder loads its models before it listens (`embedder/embedder_service/app.py`, `_lifespan`). A long first download therefore gives no health answer and can log no error.
- `docker-compose.yml` gives the embedder a `start_period` of 600 s and `restart: unless-stopped`. It sets no memory limit.
- A kill by a memory limit is a possible cause. Nobody tested it with the embedder.
- The model cache is the folder `/data/model-cache` in the container.

**Phases 1**
1. **Phase 1: State the next step on the self-hosting page**
    - **Objective:** The Docker Compose section states what to do when the embedder does not become healthy and the log shows no error.
    - **Risk:** LOW
    - **Files-touched:**
      `docs/self-hosting.md` (197 lines)
      `CHANGELOG.md`
    - **Parallel-safe:** no (only phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The page gives a next action for a silent log. It covers a load that still runs and a process that stops again and again.
        - The page presents a memory limit only as a possible cause.
        - Each command on the page is correct for Docker Compose and is safe to run.
        - `CHANGELOG.md` has one entry under `## [Unreleased]`.
        - CHECK: in `memory/`, `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_docs_contents.py tests/test_service_cli.py` EXPECT: exit status 0.
    - **Tests to Write:** none (docs only)
    - **Steps:**
        1. Verify the Docker commands and the fields that they print.
        2. Add the step to the Docker Compose section.
        3. Add the changelog entry.
        4. Run the tests that read the docs pages.

**Risks/Followups**
- The open pull request 204 also edits `docs/self-hosting.md`, in another section.

## Phase outcome
- Phase 1: APPROVED after one revision. The final review asked for one more fix in the restart branch, then approved.
- Files: `docs/self-hosting.md`, `CHANGELOG.md`.
- Open issues: none.
