# Completion report: align the CONTRIBUTING.md checks with CI

**Issue:** https://github.com/pythonlessons/memtrunk/issues/42
**PR:** https://github.com/pythonlessons/memtrunk/pull/50
**Branch:** docs/contributing-ci-checks
**Autonomy:** L3 (unattended policy on)

## Result

- The memory `ruff`, `mypy` and `pytest` commands in `CONTRIBUTING.md` now match the CI commands.
- The embedder section lists the `mypy` step and `python scripts/audit_gate.py`, in CI order.
- `CHANGELOG.md` has one entry under `## [Unreleased]` in `### Changed`.

## Reviews

- Phase 1 (LOW): full reviewer dispatch, APPROVED. One MINOR nit on the changelog wording. Atlas fixed it.
- Final whole-task review: APPROVED. One MINOR note on the unpinned ruff install, filed as a follow-up.

## Test gate

Test gate: targeted (0 tests selected by the selector). Full suite left to the MR pipeline.

- Atlas also ran `memory/tests/test_docs_contents.py`, because it reads `CONTRIBUTING.md`. 14 tests passed.
- `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` passed.
- `python -m mypy memtrunk_memory ../memtrunk_launcher` passed.
- The protected-path check exited 0.

## Follow-ups

| Item | Result | Dedupe key |
|---|---|---|
| The embedder install line does not pin `ruff` like CI | https://github.com/pythonlessons/memtrunk/issues/51 | ghcp-dedupe-e8bb202c9dcd |

## Not done on purpose

- The doc does not add the CI `pip-audit` step. The issue does not name it.
- The doc uses `-n auto`, the default of the CI `PYTEST_WORKERS` variable.

## Lessons and skill candidates

None.
