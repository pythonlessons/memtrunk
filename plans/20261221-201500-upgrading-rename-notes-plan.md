# Plan: upgrade notes for the renames that have no alias

**Issue:** https://github.com/pythonlessons/memtrunk/issues/43
**Autonomy:** L3 (unattended policy on, CLAUDE.md Git workflow section)
**Worktree:** .claude/worktrees/upgrading-rename-notes
**Branch:** docs/upgrading-rename-notes

## Objective

`docs/upgrading.md` lists the changes that need action. Three renames in `CHANGELOG.md` have no
alias and no note on that page. Add a note for each rename that needs user action.

## Decision per rename

| Rename | CHANGELOG line | Action needed | Result |
|---|---|---|---|
| LoCoMo preset `d2v3` to `d2v3-llm` | 331 | Yes. `--preset d2v3` fails now. | Note added |
| Package `benchmarks` to `memtrunk_benchmarks` | 359 | Yes. `python -m benchmarks.<module>` fails now. | Note added |
| `refuse_reserved_database` | 372 | No. It is an internal function in `memtrunk_memory/shared/settings.py`. No page documents it. | Left out |

## Phase 1: add the notes

- Risk: LOW
- Files-touched: `docs/upgrading.md`, `CHANGELOG.md`
- Parallel-safe: no
- Leaves system working: YES
- Acceptance criteria:
  - `docs/upgrading.md` names the old and the new name of the two renames above, with the action.
  - The existing notes do not change.
  - `CHANGELOG.md` has one entry under `## [Unreleased]` in `### Changed`.
  - CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_docs_contents.py tests/test_release_version_matches_changelog.py` in `memory/`. EXPECT: all pass.

## Phase outcomes

- Phase 1: implemented by atlas (docs only). Docs tests passed (15). `ruff` and `mypy` passed.
