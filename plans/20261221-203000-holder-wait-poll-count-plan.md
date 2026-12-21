# Plan: holder wait tests that catch a lock that gives up after one poll

**Issue:** https://github.com/pythonlessons/memtrunk/issues/57
**Autonomy:** L3 (unattended policy on, CLAUDE.md Git workflow section)
**Worktree:** .claude/worktrees/holder-wait-poll-count
**Branch:** test/holder-wait-poll-count

## Objective

Two tests in `memory/tests/test_sqlite_create_lock.py` assert that a second holder has not
entered the lock. The fake sleep (`_PollSignal.sleep`) sets the `polled` event on the first poll.
A lock that gives up after exactly one poll passes both tests.

Fix: the fake sleep sets the event only after about 5 polls. A lock that gives up early never
sets the event, and the test fails. Only the test double changes.

## Scope

- In scope: the `_PollSignal` class and its two users, `test_a_second_holder_waits_until_the_first_releases` and `test_a_holder_that_dies_releases_the_lock`.
- Out of scope: the lock code in `migrations.py` and every other test. The file has 348 lines and the change adds a few lines, so no split is needed.

## Phase 1: count the polls in the fake sleep

- Risk: LOW
- Files-touched: `memory/tests/test_sqlite_create_lock.py`, `CHANGELOG.md`
- Parallel-safe: no
- Leaves system working: YES
- Acceptance criteria:
  - `_PollSignal.sleep` counts polls and sets `polled` only from the fifth poll on.
  - A lock that gives up after one poll fails both holder tests. The reviewer proves this with a temporary mutant of `migrations.py` that is reverted afterwards.
  - CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_sqlite_create_lock.py` in `memory/`, run 20 times in a row. EXPECT: every run passes.
  - `ruff check` and `mypy` pass as `CLAUDE.md` lists them.
  - `CHANGELOG.md` has one entry under `## [Unreleased]` in `### Changed`.

## Phase outcomes

- Phase 1: APPROVED by a full reviewer dispatch. Files touched: `memory/tests/test_sqlite_create_lock.py` and `CHANGELOG.md`. `_PollSignal` now counts polls and sets `polled` from poll 5 on.
- A temporary one-poll mutant of `migrations.py` failed both holder tests. The reviewer reverted it.
- The test file passed 20 runs in a row. `ruff` and `mypy` passed. No open issues.
- Final whole-task review: APPROVED, no findings.
- Note: the fake sleep that this issue targets came from PR 56, which was still open at the start. Atlas waited until PR 56 merged, then branched off `develop`.
