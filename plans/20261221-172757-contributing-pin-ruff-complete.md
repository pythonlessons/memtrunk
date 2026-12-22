# Completion report: pin ruff in the CONTRIBUTING embedder install

**Issue:** https://github.com/pythonlessons/memtrunk/issues/51
**PR:** https://github.com/pythonlessons/memtrunk/pull/54
**Branch:** docs/contributing-pin-ruff
**Autonomy:** L3 (unattended policy on)

## Result

- The embedder install step in `CONTRIBUTING.md` now runs `uv pip install ruff==0.17.5`, the version that CI installs.
- A new sentence tells the reader to change both places together.
- `CHANGELOG.md` has one new entry under `## [Unreleased]`.

## Reviews

- Phase 1 (LOW): full reviewer dispatch, APPROVED, no findings.
- Final whole-task review: APPROVED, no findings.

## Test gate

Test gate: targeted (1 test, named because it reads `CONTRIBUTING.md`). Full suite left to the PR pipeline.

- `tests/test_docs_contents.py` passed: 14 tests.
- `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` passed.
- `python -m mypy memtrunk_memory ../memtrunk_launcher` passed.
- The protected-path check exited 0.

## Follow-ups

None filed. Lessons and skill candidates: none.
