# Plan: replace wall-clock asserts in two tests

**Issue:** https://github.com/pythonlessons/memtrunk/issues/48
**Autonomy:** L3 (unattended policy on, CLAUDE.md Git workflow section)
**Worktree:** .claude/worktrees/replace-wall-clock-asserts
**Branch:** test/replace-wall-clock-asserts

## Objective

Two test files assert on elapsed wall-clock time. They can fail on a slow host although the code is
correct. Replace each such assert with a check that does not depend on host speed. Keep the same
guarantee: the scan stays linear in the size of the input, and the lock wait ends at its bound.

## Design

- Scan test: count the `hashlib.sha256` calls that `_reserved_window_in` makes, with a counting
  wrapper. The guarantee is one hash per start position at most, so the count stays below the input
  length. A scan that grows faster than linear makes the count exceed that bound.
- Lock tests: patch the name `time` inside `memtrunk_memory.shared.platform.migrations` with a small
  fake object. The fake has `monotonic` and `sleep`. A fake `sleep` advances a fake clock and counts
  polls. It fails the test after a fixed poll limit, so a wait that never ends fails and does not hang.
- Two tests that use `wait(0.3)` to prove that a second holder does not enter use an event that the
  fake `sleep` sets on the first poll. The test asserts after that event, not after a fixed delay.
- No production change is planned. If one proves needed, it stays minimal and the PR states it.

## Phase 1: replace the wall-clock asserts

- Risk: LOW (test-only change)
- Files-touched: `memory/tests/test_reserved_database_names.py`, `memory/tests/test_sqlite_create_lock.py`, `CHANGELOG.md`
- Parallel-safe: no
- Leaves system working: YES
- File sizes: `test_reserved_database_names.py` has 951 lines and the other file has 306. The first file is
  over the hard limit of 800, so the change must not grow it. The test change replaces a few lines
  with a similar number of lines.
- Acceptance criteria:
  - No assert in the two files compares an elapsed wall-clock duration or depends on a short fixed
    sleep or wait to decide pass or fail.
  - Negative control per changed test: a temporary change that brings the old bug back makes the new
    test fail. The failing output goes in the PR text. The temporary change is removed.
  - CHECK: both test files, 20 runs in a row, `cd memory && python -m pytest -p no:cacheprovider -q tests/test_reserved_database_names.py tests/test_sqlite_create_lock.py`. EXPECT: every run passes.
  - Only the two test files and `CHANGELOG.md` change, plus a minimal production hook if needed.
  - `CHANGELOG.md` has an entry under `## [Unreleased]`.
  - `ruff check` and `mypy` from `CLAUDE.md` pass.

## Test gate

Test gate: targeted. The two test files cover the diff. CI runs the full suite.

## Risks and follow-ups

- The first test file is over the size limit already. Atlas must not grow it.

## Phase 1 outcome

- Verdict: APPROVED by a full reviewer dispatch. No MAJOR finding.
- Files changed: the two test files and `CHANGELOG.md`. No production change.
- Controls: five mutants failed the new tests. A lock that gives up after one poll slips past the two wait tests only. The stuck-holder test and the collision test catch it.
- Open issues: MINOR only. The one-poll gap and the loose `<= size` scan bound (7 hashes of slack).
