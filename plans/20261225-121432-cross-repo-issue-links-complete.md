**Issue:** https://github.com/pythonlessons/memtrunk/issues/170

## Plan Complete: Guard against links to issues of other repositories of the owner

**Pull request:** https://github.com/pythonlessons/memtrunk/pull/214

The hygiene guard now fails on a web link to an issue or a pull request of another repository of the same owner.

**Changes:**

- Both copies of the guard have the new kind `sibling-repository-link`, with a tree test, planted cases and accepted cases.
- Five completion reports lost one table row each. They have no other change.
- `CHANGELOG.md` has one new entry under `## [Unreleased]`.

**Deviation from the issue:** The issue and its comment name four rows. A later merge added a fifth row of the same kind. The first acceptance criterion covers it, so the change removes it too.

**Reviews:**

- Phase 1: APPROVED. One MINOR finding on a line count in the plan, now fixed.
- Final whole-task review: APPROVED.

Test gate: targeted (0 tests), full suite left to the MR pipeline

The test selection chose no extra tests. These checks ran locally:

- The guard tests in `memory/`: 31 passed, no skip.
- The guard tests in `embedder/`: 31 passed, no skip.
- `cmp` of the two guard copies: identical.
- `ruff check` in both components: passed.

**Merge:** The run merges the pull request only if CI passes, the host reports it mergeable and the protected-path check exits 0.

**Note:** An open pull request that adds a row of this kind will fail the guard after this merge.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Completion reports must not link framework issues in a project repository | debt | LOW | guarded | `agents/atlas.md:482` | ghcp-dedupe-f7ddf953b330 | filed in the framework repository, link left out on purpose |

**Lessons:** The run is unattended, so it wrote no lesson. Candidate: a tracked report in this repository must not link an issue of another repository of the owner. The guard now enforces this.
