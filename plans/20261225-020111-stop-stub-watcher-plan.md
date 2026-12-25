# Plan: stop the stub watcher of the launcher test

**Issue:** https://github.com/pythonlessons/memtrunk/issues/146
**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)
**Worktree:** `.claude/worktrees/stop-stub-watcher`
**Branch:** test/stop-stub-watcher
**Issue labels:** risk:LOW, autonomy:agent-ok

## Spec

- Objective: the launcher test leaves no stub `run.sh` process after it ends.
- In scope: the finding at `memory/tests/test_public_qa_shards.py:1053`.
- Out of scope: the product launcher `benchmarks/longmemeval/run_sharded.sh` and other test findings.
- Assumption: the fix is a test-only change.

## Phase 1: end the stub watcher

- Risk: LOW
- Files-touched:
  - `memory/tests/test_public_qa_shards.py`
  - `CHANGELOG.md`
- Parallel-safe: no (single phase)
- Leaves system working: YES
- Line count: the test file has 2007 lines. It must not grow.

### Acceptance criteria

1. The report names the reason why the stub process stays alive, with a reproduction.
2. The stub watcher loop ends on the STOP file, or when its own script is gone.
3. After the launcher test ends, no stub watcher stays alive. Allow 3 seconds. Check `failed`, `none` and `all` for `tmp_path_retention_policy`.
4. `CHECK:` in `memory/`, `python -m pytest tests/test_public_qa_shards.py -n 2 -q`. `EXPECT:` exit 0, and no `run.sh ... --watch-spend` process stays.
5. `wc -l memory/tests/test_public_qa_shards.py` gives 2007 or less.
6. `CHANGELOG.md` has one short entry under `## [Unreleased]`.

## Root cause

pytest can remove the `tmp_path` of a passed test, STOP file included, before the stub looks again.
This happens with `tmp_path_retention_policy=failed`. The old loop then never ended.

## Design choice

A first fix used a fixture that killed the process group. It needed unrelated edits to keep the line count.
The final fix changes the loop condition and moves one call into the `try`.

## Open Issues

None.
