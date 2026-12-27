## Plan Complete: Check the time left after a recall place wait

One new memory test covers a recall search that waited for a place. It fails when that search gets the full caller deadline again. No production code changed.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/250
**PR:** https://github.com/pythonlessons/memtrunk/pull/285

**Phases Completed:** 1 of 1

1. Add the case for a search after a place wait. Phase review APPROVED. Final review APPROVED.

**Coverage check that the issue asked for**

- No older case saw the fault. The mutant restarted the full caller deadline after the place wait.
- The implementer ran the recall place and recall limit test files on that mutant: 127 passed, exit 0. The older deadline case also passed.
- The final review ran six recall test files on its own mutant, without the new case: 184 passed, 1 deselected, exit 0.

**All Files Created/Modified:**

- `memory/tests/test_recall_places_deadline.py`
- `CHANGELOG.md`
- The plan file and this report of the task.

**Key Functions/Classes Added:**

- `test_a_search_after_the_wait_gets_only_the_time_that_is_left`

**Test Coverage:**

- Total tests written: 1
- `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest tests/test_recall_places_deadline.py -p no:cacheprovider -q` in `memory/`: 2 passed, exit 0.
- `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher tests/test_recall_places_deadline.py`: passed, exit 0.
- `python -m mypy memtrunk_memory ../memtrunk_launcher`: no issues in 350 source files, exit 0.
- `python -m pytest -q tests/test_public_surface_hygiene.py` in `embedder/`: 31 passed, exit 0.
- Red control: the new case failed on its assertion on the mutant, exit 1. It did not hang.
- Left to CI: the full `memory/` and `embedder/` suites.

Test gate: targeted (1 tests), full suite left to the MR pipeline

- Chosen test: `memory/tests/test_recall_places_deadline.py`.
- Reason: the project declares `Test gate: targeted` with a CI pipeline. The selector exited 0.

Revision cycles: 0

Reflection rows written: 0

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A slow wait could fail the new case on correct code | bug | LOW | guarded | memory/tests/test_recall_places_deadline.py:90 | memory/tests/test_recall_places_deadline.py | fixed in this run |
| The changelog line was hard to read | doc | LOW | guarded | CHANGELOG.md:14 | CHANGELOG.md | fixed in this run |

**Lessons and skills**

- Lesson candidate, not saved: a test of a limit across a wait must let the wait end. Else no code after the wait runs.
- Skill candidate: none.

**Left on the machine on purpose**

- The task worktree and its virtualenv stay until the merge and teardown step ends.
