# Completion report: upgrade notes for the renames that have no alias

**Issue:** https://github.com/pythonlessons/memtrunk/issues/43
**PR:** https://github.com/pythonlessons/memtrunk/pull/55
**Branch:** docs/upgrading-rename-notes
**Autonomy:** L3 (unattended policy on)

## Result

- `docs/upgrading.md` has a note for the preset rename `d2v3` to `d2v3-llm`.
- `docs/upgrading.md` has a note for the package rename `benchmarks` to `memtrunk_benchmarks`.
- The rename of `refuse_reserved_database` has no note. It is an internal function that no documented page calls.
- `CHANGELOG.md` has one entry under `## [Unreleased]` in `### Changed`.

## Reviews

- Phase 1 (LOW): full reviewer dispatch, APPROVED. Two MINOR notes about inferred wording.
- Final whole-task review: APPROVED. Two MINOR notes. Atlas fixed both (stale line numbers in the plan, one long changelog sentence).

## Test gate

Test gate: targeted (0 tests selected by the selector). Full suite left to the MR pipeline.

- Atlas ran `tests/test_docs_contents.py` and `tests/test_release_version_matches_changelog.py`, because they read the changed pages. 15 tests passed.
- `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` passed.
- `python -m mypy memtrunk_memory ../memtrunk_launcher` passed.

## Follow-ups

None filed. No finding is left open.

## Lessons and skills

No durable lesson. No skill candidate.
