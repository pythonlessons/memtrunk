# Plan: pin ruff in the CONTRIBUTING.md embedder install

**Issue:** https://github.com/pythonlessons/memtrunk/issues/51
**Autonomy:** L3 (unattended policy on, CLAUDE.md Git workflow section)
**Worktree:** .claude/worktrees/contributing-pin-ruff
**Branch:** docs/contributing-pin-ruff

## Objective

The embedder install step in `CONTRIBUTING.md` installs the same `ruff` version as CI.

## Scope

- In scope: `CONTRIBUTING.md` embedder section and one `CHANGELOG.md` entry.
- Out of scope: any other finding.

## Phase 1: pin the version

- **Risk:** LOW
- **Files-touched:** `CONTRIBUTING.md`, `CHANGELOG.md`
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Acceptance criteria:**
  - The line `uv pip install ruff==0.17.5` is in the embedder section of `CONTRIBUTING.md`.
  - CHECK: `grep -n "ruff==" CONTRIBUTING.md .github/workflows/ci.yml` in the repository root. EXPECT: both files show `ruff==0.17.5`.
  - CHECK: `PYTHONPATH=.. python -m pytest -q tests/test_docs_contents.py` in `memory/`. EXPECT: all tests pass.
  - `CHANGELOG.md` has one new entry under `## [Unreleased]`.

## Test gate

Targeted. `memory/tests/test_docs_contents.py` reads `CONTRIBUTING.md`. Run it with `ruff` and `mypy`.
