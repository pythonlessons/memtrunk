## Plan Complete: Mask the dot parts of a token and the rest of its value

The storage scrub masks the further parts of a token that contains dots. It also hides the rest of a value that starts with a secret, up to white space, a quote or the end of the value. The pull request is https://github.com/pythonlessons/memtrunk/pull/231.

**Phases Completed:** 1 of 1
1. Phase 1: Scrub rules, tests and documentation. The final review returned APPROVED for the commit `19de0f9`. After that commit, only this report was added.

**All Files Created/Modified:**
- `memory/memtrunk_memory/shared/text_scrub.py`
- `memory/tests/test_text_scrub_dots.py` (new)
- `memory/tests/test_text_scrub_forms.py`
- `memory/tests/test_text_scrub_escapes.py`
- `docs/how-it-works.md`
- `memory/README.md`
- `CHANGELOG.md`

**Key Functions/Classes Added:**
- `_dot_parts` builds the pattern for the parts behind the dots of a token.
- `_drop_behind_masks` hides the rest of a value behind a mask.
- `_hide_url_password` hides a URL password over 256 characters.

**Test Coverage:**
- CI on `19de0f9`: 11 of 11 jobs passed. The job `memory (py3.13)` needed three attempts:
  - Attempt 1: 1 failed. The test `test_the_scaling_check_fails_for_a_span_scan_with_no_bound` expects a slow scan to fail the run time check, and the check passed. The test does not use the scrub.
  - Attempt 2: 34 failed. All are run time checks of the scrub with a ratio of 8.1 to 10.6, and the limit is 8.0. The same 34 checks passed in attempt 1.
  - Attempt 3: 18443 passed, 627 skipped.
- A count of the processor instructions explains attempt 2. Each of the 34 inputs was counted at three sizes, each 4 times larger than the one before. The count grew by 4.00 in each step, so the work grows in a straight line. The slow scan of attempt 1 grew by 15.9.
- So the red checks came from the measured time and not from the scrub. The count does not show why the time changed. Issue 239 records the same effect in a change that touches no scrub code.
- Local tests before the pull request: 3953 passed and 21 skipped in 12 test files that use the scrub. `ruff check` and `mypy` pass.
- 27 test cases fail on an earlier version of this change. A test fails for each of the 52 changed versions of the scrub rules that were tried.

Test gate: targeted, full suite left to the CI of the pull request

**Notes**
- The scrub works on patterns, so it cannot find every secret. `docs/how-it-works.md` lists the forms that stay visible.
- More normal text is hidden when it is joined to a masked value without a space.
- There is no migration, no new setting and no new dependency. Stored rows do not change.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A text scrub ratio test failed once on the Python 3.12 CI job | bug | LOW | guarded | `memory/tests/test_text_scrub_shapes.py:719` | ghcp-dedupe-edcfb04ac0e4 | https://github.com/pythonlessons/memtrunk/issues/239 |
| Many scaling cases run too fast for the ratio check to see growth | debt | LOW | guarded | `memory/tests/_cpu_ratio.py:17` | ghcp-dedupe-9c36d770568a | https://github.com/pythonlessons/memtrunk/issues/207 |
