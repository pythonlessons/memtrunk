## Plan Complete: Make the caller deadline test of a waiting recall independent of the runner

The test now controls its clocks. The deadline of the caller passes only after the recall waits for a place. Production code does not change.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/247
**PR:** https://github.com/pythonlessons/memtrunk/pull/248
**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Phases Completed:** 1 of 1

1. Phase 1: Control the clocks of the caller deadline test. The review verdict is APPROVED.

**All Files Created/Modified:**

- `memory/tests/test_recall_places_deadline.py` (new)
- `memory/tests/test_recall_places.py` (581 to 544 lines after the merge with PR 246)
- `CHANGELOG.md`

**Test Coverage:**

- Tests moved and rewritten: 1.
- The phase `CHECK:` command passed on the final tree with 76 tests.
- `ruff check`, `ruff format --check` on the two test files and `mypy` passed.
- A mutant that ignores the caller deadline makes the new test fail.
- A second mutant, where the place wait ignores the cancel from the deadline, also makes it fail.
- With a delay of 1.2 s or 15 s before the wait, the old test fails and the new test passes.

Test gate: targeted (2 tests), full suite left to the MR pipeline

- `memory/tests/test_recall_places.py` (changed file, also named by the issue)
- `memory/tests/test_recall_places_deadline.py` (new file)

**Notes:**

- The 20 s guards of the test still limit a very slow runner.
- PR 246 merged during this run. It removed the test next to this one, so the sync had one mechanical conflict.
- The resolution keeps both removals and removes `MAX_MS`, which has no user after them. This resolves issue 249.
- A second full review of the merged tree is APPROVED. The `CHECK:` command plus `test_recall_places_time.py` passed with 76 tests.
- The first full pipeline failed in one job, `memory (py3.12)`. One test failed: `test_an_erase_over_several_batches_takes_each_turn[session]`.
- That test counts with a real time limit. The log showed a `TimeoutError`. This task does not touch that code. It passed for Python 3.13 and 3.14.
- A new commit starts a new pipeline. The run merges only when every check of that pipeline passes.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Remove the unused MAX_MS constant of the recall places test | debt | LOW | guarded | memory/tests/test_recall_places.py:58 | ghcp-dedupe-1c73fb0fb06e | https://github.com/pythonlessons/memtrunk/issues/249 |
| Check that a search after a place wait gets only the remaining caller time | debt | LOW | guarded | memory/tests/test_recall_places_deadline.py:47 | ghcp-dedupe-84071dc098c9 | https://github.com/pythonlessons/memtrunk/issues/250 |
| The waiting turns count test can fail on a slow runner | bug | LOW | guarded | memory/tests/test_erase_of_waiting_turns.py:220 | ghcp-dedupe-62d7bc45875f | https://github.com/pythonlessons/memtrunk/issues/253 |

**Knowledge base:** no update is needed. The project has no knowledge-base folder.
