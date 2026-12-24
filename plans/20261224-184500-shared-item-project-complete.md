# Completion report: a shared item names the project of the request

**Plan:** `plans/20261224-184500-shared-item-project-plan.md`
**Branch:** `fix/shared-item-project`
**Review:** APPROVED, no revision cycle

## Result

- `project` of a shared `memory_recall` item is the project of the request.
- A `knowledgeType` of a shared row that is not a known type is left out. The line of the note then shows the role.
- An item of the caller keeps its values. The text of a note does not change.
- One test holds a decision for each field of a shared item.

## Tests

- The new file has 12 tests. All pass, exit 0.
- Review runs: 381 passed and 9 skipped in 8 files, 3678 passed and 21 skipped in 12 files, exit 0.
- `ruff check` and `mypy` on the package pass.
- Mutants: the reviewer made 15 changes to the code. A test failed each time.
- Test gate: targeted, full suite left to the pipeline of the pull request. The PostgreSQL tests did not run here.

Revision cycles: 0
Reflection rows written: 0

## Follow-ups

| Finding | Result |
|---|---|
| Lint finding in the new test file | fixed in this run |
| No test tied the two lists of known types | fixed in this run |
