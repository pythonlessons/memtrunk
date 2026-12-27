# Plan: remove the unused MAX_MS constant of the recall places test

**Issue:** https://github.com/pythonlessons/memtrunk/issues/249
**Autonomy:** L3 (unattended policy on, CLAUDE.md:25)
**Worktree:** .claude/worktrees/remove-unused-max-ms
**Branch:** test/remove-unused-max-ms
**Base:** `origin/develop` at `a77c9b1`
**Status:** escalated to the owner. The issue needs no code change.

## Spec

- Objective: `memory/tests/test_recall_places.py` defines no unused `MAX_MS`.
- Scope: `memory/tests`. No other file is in scope.
- Risk: LOW (label `risk:LOW`). Autonomy label: `autonomy:guarded`.

## Phase 1: check the acceptance criterion

- Risk: LOW
- Files-touched: none
- Parallel-safe: yes
- Leaves system working: YES
- Acceptance criteria: the file defines no unused `MAX_MS`.
  - CHECK: `git grep -nw MAX_MS -- memory/tests/test_recall_places.py` (cwd: repository root)
  - EXPECT: exit status 1 and no output.

### Result

- The check ran on `a77c9b1` and gave exit status 1 with no output. The criterion is met.
- `git log -S"MAX_MS = 1000" -m --first-parent` names the merge of PR #248 (`3039e39`) as the removal on `develop`.
- The file still has the lower-case parameter `max_ms` and the string `MEMORY_RECALL_MAX_MS`. Both are in use and are not the constant of the issue.
- `MAX_MS` in `memory/tests/test_recall_limits.py` is a different constant. That file uses it.
- No test ran, because this run changes no code.

## Open Issues

The issue is already fixed on `develop`. The framework rules leave the close of such an issue to the owner. A pull request with `Closes` and no code change would go around that rule, so this run opens none.

1. Close the issue as resolved by PR #248 (recommended). The criterion is met.
2. Keep the issue open and add the work that is left to its text.

The branch holds only this plan. The owner can delete the branch after the decision.
