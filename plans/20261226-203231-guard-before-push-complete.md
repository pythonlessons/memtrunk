## Plan Complete: Run the tracked-file guard before each push

`CLAUDE.md` "Run and test" now asks to add new files to git and run the tracked-file guard before each push. The guard then checks new plan and report files.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/162
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/264
**Branch:** `docs/guard-before-push`

The run does not merge the pull request, because `CLAUDE.md` is a protected path. The owner merges it.

**Phases Completed:** 1 of 1
1. Phase 1: Add the rule and the changelog entry. The phase review and the final review returned APPROVED.

**All Files Created/Modified:**
- `CLAUDE.md`
- `CHANGELOG.md`
- The plan file and this report

**Key Functions/Classes Added:**
- None. The change is text only.

**Test Coverage:**
- Total tests written: 0. The planted plan file is the red control.
- Run in `embedder/`: `python -m pytest -q -p no:cacheprovider tests/test_public_surface_hygiene.py`: 31 passed, exit 0.
- Run in `embedder/`, with a planted home path in a new plan file that git tracks: exit 1. The failure named that file.
- Run in `embedder/`, with that file untracked: 31 passed, exit 0.
- Run `ruff check` for `embedder/` and `memory/`: passed.
- Run by the final review in `memory/`, the tests that read the changed files: 178 passed, exit 0.
- Left to CI: the full `memory` and `embedder` suites and `mypy` (`.github/workflows/ci.yml`).

Test gate: targeted (1 tests), full suite left to the MR pipeline

- Chosen test: `embedder/tests/test_public_surface_hygiene.py`.
- Reason: the issue names it. The run passed it to the selector with `--named`.

**Assumptions**
- A written rule is the smallest fix inside this repository.
- A tracked `pre-push` hook needs a git setting in each clone, so this change does not add one.
- The test selector belongs to the shared agent framework, so this change does not edit it.

Revision cycles: 0

Reflection rows written: 0

**Candidates**
- Lesson candidate: none.
- Skill candidate: none.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| The test selection also misses the reserved-name guard for plan files | debt | LOW | guarded | `memory/tests/test_reserved_name_hygiene.py:60` | `memory/tests/test_reserved_name_hygiene.py` | not filed: low risk |
| Nothing enforces the written rule | debt | LOW | guarded | `CLAUDE.md:13` | `CLAUDE.md` | not filed: low risk |
