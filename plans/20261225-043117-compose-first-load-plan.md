## Plan: Allow a long first model load in Compose

The embedder loads its models before it accepts requests. Its Compose healthcheck gives up after about 170 seconds, so `docker compose up` can fail. This plan gives the first load a 10 minute start period and states that allowance in the self-hosting page.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/166
**Worktree:** `.claude/worktrees/compose-first-load`
**Branch:** fix/compose-first-load

**Autonomy:** L3 (unattended policy `on`, CLAUDE.md:20)

**Merge:** `docker-compose.yml` matches the protected glob `docker-compose*`. The run opens a PR and does not merge it.

**Assumptions**
- A start period of 600 seconds is the reversible default. The steward triage suggests a longer start period.
- A successful probe marks the container healthy at once, so a fast start does not get slower. Phase 1 confirms this.
- A broken embedder is reported later, after about 650 seconds in place of about 170 seconds. This is the accepted cost.

**Phases (1)**
1. **Phase 1: Longer start period and stated allowance**
    - **Objective:** A first load of up to about 10 minutes does not fail the first `docker compose up`.
    - **Risk:** LOW
    - **Files-touched:**
      - `docker-compose.yml`
      - `docs/self-hosting.md` (183 lines)
      - `memory/tests/test_service_cli.py` (426 lines)
      - `CHANGELOG.md`
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - The `memtrunk-embedder` healthcheck in `docker-compose.yml` has `start_period: 600s`. A comment states the reason.
      - `docs/self-hosting.md` states the first-load allowance and what to do when a load takes longer.
      - One test fails when the start period drops below 600 seconds or when the page stops stating the allowance.
      - A stub embedder that listens after 180 seconds fails `docker compose up` with the old healthcheck and passes with the new one.
      - `CHANGELOG.md` has an entry under `## [Unreleased]`.
      - CHECK: `POSTGRES_PASSWORD=x docker compose config -q` in the worktree root. EXPECT: exit 0.
      - CHECK: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_service_cli.py tests/test_docs_contents.py` in `memory/` with `MEMTRUNK_MEMORY_EXTENSIONS=off`. EXPECT: all pass.
    - **Tests to Write:** `test_compose_allows_a_long_first_model_load`
    - **Steps:**
        1. Write the failing test.
        2. Change the compose healthcheck and the page.
        3. Run the reproduction with the old and the new healthcheck.
        4. Run the tests, ruff and mypy.

**Risks/Followups**
- `embedder/Dockerfile:81` keeps `--start-period=120s`. Compose overrides it. A plain `docker run` can show `unhealthy` during a long load, but nothing depends on that state. The issue scope excludes it.

## Phase outcome
- Phase 1: APPROVED. Files: `docker-compose.yml`, `docs/self-hosting.md`, `memory/tests/test_service_cli.py`, `CHANGELOG.md`.
- Stub reproduction with a 180 second load: the old healthcheck failed at 163.5 s, the new one passed at 183.8 s.
- One MINOR review point (no step for a logged error) is fixed in the page.
