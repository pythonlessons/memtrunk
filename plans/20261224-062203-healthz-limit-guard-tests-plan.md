## Plan: pin the health status time limit and the in-flight guard

Two tests-only changes close two gaps in the selection health tests. The test file is over the size target, so Phase 1 splits it first.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/73
**Batch:** https://github.com/pythonlessons/memtrunk/issues/73, https://github.com/pythonlessons/memtrunk/issues/74
**Worktree:** `.claude/worktrees/healthz-limit-guard-tests`
**Branch:** `test/healthz-limit-guard-tests`
**Base:** `origin/develop` at `212cac2`
**Issue labels:** both issues have `risk:LOW` and `autonomy:agent-ok`
**Autonomy:** L3 (unattended policy `on`, CLAUDE.md:20)
**Merge policy:** `auto` (CLAUDE.md:18)
**Test gate:** `targeted`
**Review gate:** off (no declaration)

## Assumptions

- The run is unattended. It uses a task worktree and it skips the plan approval prompt.
- "Too short for a provider that answers at once" means a limit under 0.1 s.
- A limit over 1 s counts as removed, because operators probe `/healthz` every few seconds.
- The new test must not depend on the speed of the status thread. Issue 66 asked for this.

## Phase 1: split the test file (pure move)

- **Risk:** LOW
- **Files-touched:**
  - `memory/tests/test_healthz_selection.py` (653 lines now)
  - `memory/tests/test_healthz_selection_status.py` (new)
  - `memory/tests/healthz_selection_support.py` (new)
- **Parallel-safe:** yes
- **Leaves system working:** YES

### Design

1. The support module holds what both test files use. These are the fixture `stand_in_places` and the helpers `_Bare`, `_Reporting`, `_hold_seat` and `_block`.
2. The new test file holds the tests of the extension `status()` report and of the filter. It also holds `_Endless` and `_HostileMapping`.
3. The old file keeps the tests of the artifact, the local provider, the old keys and the open block.
4. No test body changes. No test name changes. Only the module docstrings and the imports change.

### Acceptance criteria

All commands run in `memory/` of the worktree with `MEMTRUNK_MEMORY_EXTENSIONS=off`.

- CHECK: `.venv/bin/python -m pytest -p no:cacheprovider -q --basetemp="$TMPDIR/pt-healthz" tests/test_healthz_selection.py tests/test_healthz_selection_status.py`
  EXPECT: exit 0, with the same number of passed tests as `tests/test_healthz_selection.py` alone at the base commit.
- CHECK: `wc -l tests/test_healthz_selection.py tests/test_healthz_selection_status.py tests/healthz_selection_support.py`
  EXPECT: each file has fewer than 500 lines.
- CHECK: `ruff check --config pyproject.toml` and `ruff format --check` on the three files.
  EXPECT: no new finding compared with the base commit.
- Each moved function and class has the same source as at the base commit.

## Phase 2: add the two tests

- **Risk:** LOW
- **Files-touched:**
  - `memory/tests/test_healthz_selection_status.py`
  - `CHANGELOG.md`
- **Parallel-safe:** no, it depends on Phase 1
- **Leaves system working:** YES

### Design

1. Issue 73: one new test. The module reads the production value of `STATUS_TIMEOUT_S` at import, before the fixture replaces it. The test restores that value. It records each limit that the probe passes to `asyncio.wait_for`. The recorded call then waits with a generous limit, so a late thread start cannot fail the test.
2. The test asserts that a provider that answers at once reports, that the probe passed exactly one limit, and that the limit is from 0.1 s to 1 s.
3. Issue 74: the hung provider test keeps the in-flight future of the first probe. It asserts after each later probe that the future is the same object. The assert message states the claim.
4. No production code changes.

### Acceptance criteria

- CHECK: the pytest command of Phase 1.
  EXPECT: exit 0, with one more passed test than after Phase 1.
- Negative control, issue 73. Each of these changes of `selection_health.py` makes the new test fail: `STATUS_TIMEOUT_S` is `0.0`, `STATUS_TIMEOUT_S` is `None`, and the wait has no time limit.
- Negative control, issue 74. Without the in-flight guard, the hung provider test fails on the new assert and not on `CancelledError`.
- Restore `selection_health.py` after each control. `git diff origin/develop -- memory/memtrunk_memory` is empty at the end.
- CHECK: `ruff check --config pyproject.toml` and `ruff format --check` on the changed test file.
  EXPECT: no new finding.
- `CHANGELOG.md` has one new entry under `## [Unreleased]`.

## Risks and follow-ups

- The test for issue 73 reads how the probe waits. A change from `asyncio.wait_for` to another wait makes the test fail, and then the test needs an update.

## Phase outcome

- Phase 1: APPROVED. The split is a pure move. The two test files passed 46 of 46 tests, as the old file did.
- Phase 2: APPROVED. The files are the status test file and `CHANGELOG.md`. The two test files passed 47 of 47 tests. All four negative controls failed as planned.
