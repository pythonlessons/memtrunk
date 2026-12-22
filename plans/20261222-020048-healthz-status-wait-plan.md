**Issue:** https://github.com/pythonlessons/memtrunk/issues/66

# Plan: selection health tests must not need a fast status thread

**Autonomy:** L3 (unattended policy `on`, CLAUDE.md:20)
**Worktree:** `.claude/worktrees/healthz-status-wait`
**Branch:** `test/healthz-status-wait`
**Base:** `origin/develop` at `652440f`
**Issue labels:** `risk:LOW`, `autonomy:agent-ok`
**Review gate:** off (no declaration)

## Assumptions

- The run is unattended. It uses a task worktree and it skips the plan approval prompt.
- "A delay on the status thread" covers two cases. The first is a slow call on the running thread. The second is a late thread start.

## Baseline

- Without a delay, 46 of 46 tests of the file pass.
- With a 250 ms delay on each call, 8 tests fail.
- With a 250 ms late thread start, 8 tests fail. One of them is the endless report test. The hung provider test passes in this case.

## Phase 1: make the tests independent of the thread speed

- **Risk:** LOW
- **Files-touched:**
  - `memory/tests/test_healthz_selection.py`
  - `CHANGELOG.md`
- **Parallel-safe:** yes (only phase)
- **Leaves system working:** YES

### Design

1. The autouse fixture `stand_in_places` sets `STATUS_TIMEOUT_S` to 30 s. Every test that expects a status then has a generous limit.
2. Delete the class `_Hung`. `_Reporting` with `held=True` does the same job.
3. `_Reporting` gets an `entered` event. `status()` sets it when a call starts.
4. The hung provider test waits for `entered` before it asserts the call count. It raises the limit to 30 s before the recovery call.
5. The endless report test needs a running call, because it waits for the result of `_inflight`. Raise its limit from 0.05 s to 1 s.
6. In the failing report test, only the held case sets a short limit of 1 s. The other cases need the call to run, or they test nothing.
7. The same test asserts `entered` in every case. A late thread start can then not hide a missing call.
8. In the hung provider test, the first probe has a limit of 1 s. The other 49 probes keep 20 ms. A cancelled first call then cannot fail the test.

The file has 656 lines, which is over the 500 line target. The change must not grow it. Step 2 makes it shorter.

No production code changes.

### Acceptance criteria

All commands run in `memory/` of the worktree with `MEMTRUNK_MEMORY_EXTENSIONS=off`.

- CHECK: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_healthz_selection.py`
  EXPECT: exit 0, 46 passed.
- CHECK: the same command with `-p delay_status`, `DELAY_MODE=call` and then `DELAY_MODE=start`. The scratch plugin `delay_status.py` lives in a scratch folder outside the workspace. Its folder goes on `PYTHONPATH`. It delays the status thread by 250 ms.
  EXPECT: exit 0, 46 passed, in each mode.
- CHECK: `ruff check --config pyproject.toml tests/test_healthz_selection.py` and `ruff format --check tests/test_healthz_selection.py`
  EXPECT: no new finding compared with the base commit.
- CHECK: `wc -l tests/test_healthz_selection.py`
  EXPECT: fewer than 656 lines.
- Negative control: remove the `_inflight` guard in `selection_health._extension_status` for one run. The hung provider test must fail. Restore the file after the run.
- `CHANGELOG.md` has one new entry under `## [Unreleased]`.

## Risks and follow-ups

- A thread delay of 1 s or more can still fail the hung, slow or endless test. The issue asks for 250 ms.

## Resume

- A first run stopped from outside. It left uncommitted edits. This run checked them and added design items 7 and 8, and the 1 s limit of item 6.

## Phase outcome

- Phase 1: APPROVED. The files are the test file and `CHANGELOG.md`. The negative control of the reviewer passed.
- Final whole-task review: APPROVED. No open issue.
