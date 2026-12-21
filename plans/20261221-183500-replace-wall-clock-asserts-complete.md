# Completion report: replace wall-clock asserts in two tests

**Issue:** https://github.com/pythonlessons/memtrunk/issues/48
**PR:** https://github.com/pythonlessons/memtrunk/pull/56
**Branch:** test/replace-wall-clock-asserts
**Autonomy:** L3 (unattended policy on)

## Result

- The scan test counts `hashlib.sha256` calls. It asserts that the count stays at or below the input size.
- The stuck-holder test uses a fake clock in place of `time` inside `migrations`. The fake `sleep` fails after 1000 polls, so a wait that never ends fails and does not hang.
- Two holder tests wait for a poll signal and no longer use `wait(0.3)`.
- A 5 second wait for the second holder to enter now uses the 60 second hang bound.
- No production code changed. `CHANGELOG.md` has one entry under `## [Unreleased]` in `### Changed`.
- `test_reserved_database_names.py` shrank from 951 to 945 lines.

## Reviews

- Phase 1 (LOW): full reviewer dispatch, APPROVED. Three MINOR notes.
- Final whole-task review: APPROVED. One MINOR note led to a small fix (the 5 second wait). Atlas ran the changed test file, `ruff` and format check after that fix, and all passed.
- Five mutants failed the new tests, as the PR text lists.

## Test gate

Test gate: targeted (2 tests), full suite left to the MR pipeline.

- The selector chose `tests/test_reserved_database_names.py` and `tests/test_sqlite_create_lock.py`.
- Both files ran 20 times in a row. All 20 runs passed.
- `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` passed.
- `python -m mypy memtrunk_memory ../memtrunk_launcher` passed.
- The protected-path check exited 0.

## Follow-ups

| Item | Result | Dedupe key |
|---|---|---|
| A lock that gives up after one poll passes the two holder wait tests | https://github.com/pythonlessons/memtrunk/issues/57 | ghcp-dedupe-b11d6fa4b510 |

Other MINOR notes need no issue. The scan bound has 7 hashes of slack. The scan test counts hashes only, so it cannot see a slowdown in `unquote` or the regex.

## Lessons and skills

No durable lesson. No skill candidate.
