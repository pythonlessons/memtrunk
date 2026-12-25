**Issue:** https://github.com/pythonlessons/memtrunk/issues/170

# Plan: Guard against links to issues of other repositories of the owner

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)
**Worktree:** .claude/worktrees/cross-repo-issue-links
**Branch:** fix/cross-repo-issue-links
**Risk:** LOW
**Test gate:** targeted

## Objective

No tracked file links to an issue or a pull request of another repository of the same GitHub owner. The hygiene guard fails on such a link.

## Assumptions

- The issue names three rows and a comment adds a fourth. A later merge added a fifth row of the same kind. The first acceptance criterion covers it, so this task removes all five.
- The guard holds the owner and the name of this repository as constants. A lookup of the Git remote would change the result in a fork.
- The guard checks web links only. The short `owner/name#number` form does not become a link in a tracked file.

## Phase 1: Remove the rows and extend the guard

- **Risk:** LOW
- **Files-touched:**
  - `memory/tests/test_public_surface_hygiene.py` (218 lines before the change)
  - `embedder/tests/test_public_surface_hygiene.py` (218 lines before the change)
  - `CHANGELOG.md`
  - In the plans folder, `20261222-002809-entity-orphan-cleanup-complete.md`
  - In the plans folder, `20261222-052915-embedder-off-loop-load-complete.md`
  - In the plans folder, `20261225-033142-outage-alert-load-complete.md`
  - In the plans folder, `20261225-105019-stable-scaling-and-push-tests-complete.md`
  - In the plans folder, `20261225-111212-selfhost-unhealthy-no-error-complete.md`
- **Parallel-safe:** no (one phase)
- **Leaves system working:** YES
- **Acceptance criteria:**
  - The guard reports a planted link to an issue or a pull request of another repository of the owner.
  - The guard also reports such a link when the repository name starts with the name of this repository.
  - The guard accepts links to this repository and links to repositories of other owners.
  - Each of the five reports loses exactly one table row and has no other change.
  - No new text names another repository of the owner.
  - CHECK: `cmp memory/tests/test_public_surface_hygiene.py embedder/tests/test_public_surface_hygiene.py` in the worktree root. EXPECT: exit 0.
  - CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_public_surface_hygiene.py` in `memory/`. EXPECT: exit 0 and no skip.
  - CHECK: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_public_surface_hygiene.py` in `embedder/`. EXPECT: exit 0 and no skip.

## Risks and follow-ups

- An open pull request that adds a row of this kind will fail the guard after this merge. That is the intended result.
