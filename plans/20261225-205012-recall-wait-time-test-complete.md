## Plan Complete: Recall wait time test without a runner speed limit

The test `test_the_wait_counts_against_the_maximum_time` no longer depends on the speed of the runner. It moves the clock of the event loop past the maximum time only after the recall waits. It also uses a fake clock for the timing line. Production code does not change.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/243
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/246

**Phases Completed:** 1 of 1
1. Phase 1: Control the clocks of the test. The phase review and the final review ended APPROVED.

**All Files Created/Modified:**
- `memory/tests/test_recall_places_time.py` (new)
- `memory/tests/test_recall_places.py` (581 to 560 lines)
- `CHANGELOG.md`
- The plan file and this completion report

**Proofs:**
- With a delay over 1000 ms before the wait, the old test failed and the new test passed.
- With a mutant that stops the maximum time during the wait, the new test failed for all six entries.
- With a mutant that takes the place outside the maximum time in `limited_search` only, only the `recall` entry failed. The other entries keep their own outer limit, so this is correct.

**Limit:** the work before the wait must still end within the 20 s guard of the helper `_until`.

**Test coverage:**
- The targeted run on the merged tree gave 45 passed.
- `ruff check` and `mypy` passed on the merged tree.

Test gate: targeted (2 tests), full suite left to the MR pipeline

- Tests: `memory/tests/test_recall_places.py` and `memory/tests/test_recall_places_time.py`.
- Reason: `CLAUDE.md` declares `Test gate: targeted`, and these files cover the diff.

**Knowledge base:** no structural change. The run is unattended, so it saves no lesson and no skill.

**Lesson candidate:** a tracked file must not name a plan file by its path. The hygiene test `test_public_surface_hygiene.py` fails on it. The test gate selection does not pick that test for a change in a Markdown file. The first pipeline run failed on this report, and a later commit fixed it.

**Pipeline record:**
- One run failed on the hygiene test, because this report named plan files by path.
- One run failed in `wheel dense smoke` with an empty recall. The cause is not known, and issue 252 records it.
- This report commit starts a new run. The merge needs every check of that run to pass.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| The caller deadline test of a waiting recall can fail on a slow runner | debt | LOW | guarded | `memory/tests/test_recall_places.py:386` | `ghcp-dedupe-3256c7a19116` | https://github.com/pythonlessons/memtrunk/issues/247 |
| The wheel dense smoke can fail with an empty recall | bug | LOW | guarded | `scripts/wheel_smoke.sh:263` | `ghcp-dedupe-410c8cb1b17e` | https://github.com/pythonlessons/memtrunk/issues/252 |
