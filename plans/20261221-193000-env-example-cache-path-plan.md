# Plan: root .env.example and MEMORY_EMBEDDING_CACHE_PATH

**Issue:** https://github.com/pythonlessons/memtrunk/issues/46
**Autonomy:** L3 (unattended policy on, CLAUDE.md Git workflow section)
**Worktree:** .claude/worktrees/env-example-cache-path
**Branch:** docs/env-example-cache-path

## Objective

Decide whether the root `.env.example` must list `MEMORY_EMBEDDING_CACHE_PATH`.
The rule from `CONTRIBUTING.md` is simple. A Docker Compose variable goes in the root file. A memory setting goes in `memory/.env.example`.

## Finding

`docker-compose.yml` does not pass `MEMORY_EMBEDDING_CACHE_PATH` to any service.

- The `memtrunk-embedder` service sets `HOST`, `MEMORY_ALLOW_UNLISTED_MODELS` and `MEMORY_RERANKER_PROVIDER` (lines 24 to 27).
- The `memtrunk-memory` service sets `HOST`, `MEMORY_DATABASE_URL`, `MEMORY_DATABASE_DIRECT_URL`, `MEMORY_EMBEDDER_URL`, `MEMORY_SERVICE_AUTH_TOKEN` and `MEMORY_ENDPOINT_ENCRYPTION_KEY` (lines 51 to 57).
- The file has no `env_file` key and no `${MEMORY_EMBEDDING_CACHE_PATH}` reference.
- The memory service in Compose uses the embedder service, so the `local` provider cache does not apply there.

## Decision

Change no file outside `plans/`. The current state is right. The variable stays only in `memory/.env.example:43`, where `CONTRIBUTING.md` puts a memory setting.

## Phase 1: verify and report

- **Risk:** LOW
- **Files-touched:** `plans/20261221-193000-env-example-cache-path-plan.md`, `plans/20261221-193000-env-example-cache-path-complete.md`
- **Parallel-safe:** no (single phase)
- **Leaves system working:** YES
- **Acceptance criteria:**
  - The PR states that `docker-compose.yml` does not pass the variable, with file and line proof.
  - CHECK: `grep -n "MEMORY_EMBEDDING_CACHE_PATH" docker-compose.yml` in the repository root. EXPECT: no output, exit 1.
  - CHECK: `git diff --name-only origin/develop...HEAD`. EXPECT: only files under `plans/`.
  - The root `.env.example` is unchanged.

## Test gate

Targeted. The diff holds no code and no test target. Atlas runs the selector and the two lint gates from `CLAUDE.md`.

## Risks and follow-ups

None. No changelog entry applies, because no user-visible behavior changes.

## Phase outcomes

- Phase 1: APPROVED by a full reviewer dispatch. Files touched: the plan file only. The grep CHECK exited 1 and the diff holds only `plans/`. No open issues.
