# Plan: align the CONTRIBUTING.md checks with CI

**Issue:** https://github.com/pythonlessons/memtrunk/issues/42
**Autonomy:** L3 (unattended policy on, CLAUDE.md Unattended policy line)
**Worktree:** .claude/worktrees/contributing-ci-checks
**Branch:** docs/contributing-ci-checks
**Classification:** Standard, one phase, docs only.

## Objective

Each check command in the memory and embedder sections of `CONTRIBUTING.md` matches the command in `.github/workflows/ci.yml`.

## Scope

- In scope: `CONTRIBUTING.md`, and one entry under `## [Unreleased]` in `CHANGELOG.md`.
- Out of scope: the workflow file, lock files, version files.

## Phase 1: edit CONTRIBUTING.md and CHANGELOG.md

- Risk: LOW
- Files-touched: `CONTRIBUTING.md`, `CHANGELOG.md`
- Parallel-safe: no (single phase)
- Leaves system working: YES
- Acceptance criteria:
  - The memory ruff command reads `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`.
  - The memory mypy command reads `python -m mypy memtrunk_memory ../memtrunk_launcher`.
  - The memory pytest command matches the flags of the CI step `Tests (SQLite)`, with `-n auto`.
  - The embedder section lists the mypy command of the CI step `Mypy` and `python scripts/audit_gate.py`.
  - Only the two files above change.
  - CHECK: `git diff --name-only origin/develop` from the worktree root. EXPECT: exactly `CHANGELOG.md`, `CONTRIBUTING.md` and the plan files under `plans/`.

## Risks and follow-ups

- The CI pytest step reads `PYTEST_WORKERS` with a default of `auto`. The doc uses `-n auto`.
- The CI memory job also runs `pip-audit`. The issue does not name it, so the doc does not add it.
- The embedder install line `uv pip install ruff` differs from the CI pin `ruff==0.17.5`. It is an install step, so this task leaves it.
