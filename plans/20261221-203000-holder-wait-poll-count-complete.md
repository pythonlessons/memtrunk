# Completion report: holder wait tests that catch a lock that gives up after one poll

**Issue:** https://github.com/pythonlessons/memtrunk/issues/57
**PR:** https://github.com/pythonlessons/memtrunk/pull/58
**Branch:** test/holder-wait-poll-count
**Autonomy:** L3 (unattended policy on)

## Result

- `_PollSignal.sleep` in `memory/tests/test_sqlite_create_lock.py` counts polls. It sets `polled` from poll 5 on.
- A lock that gives up after one poll now fails both holder tests.
- Only the test double changed. `CHANGELOG.md` has one entry under `## [Unreleased]` in `### Changed`.

## Reviews

- Phase 1 (LOW): full reviewer dispatch, APPROVED, no findings.
- Final whole-task review: APPROVED, no findings.

## Test gate

Test gate: targeted (1 test file, `tests/test_sqlite_create_lock.py`). The MR pipeline runs the full suite.

- The test file passed 20 runs in a row with `-p no:cacheprovider`. It also passed once on the final tree.
- A temporary one-poll mutant of `migrations.py` failed both holder tests. The reviewer reverted it.
- `ruff check` and `mypy` passed as `CLAUDE.md` lists them.
- The protected-path check exited 0.

## Follow-ups

| Item | Result | Dedupe key |
|---|---|---|
| None found | not applicable | not applicable |

## Notes

- The fake sleep that issue 57 targets came from PR 56, which was open at the start. Atlas waited for the merge of PR 56, then branched off `develop`.
- Skill candidates and lessons: none.
