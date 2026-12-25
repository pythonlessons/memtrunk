## Plan Complete: Compare runs of equal length in the run time check

The run time check of the memory tests now compares two sides that do the same work. Four small runs stand against one large run of four times the size, and the median of five rounds decides. The change touches tests and the changelog only. It is in the pull request of this branch.

**Issues:** https://github.com/pythonlessons/memtrunk/issues/239, https://github.com/pythonlessons/memtrunk/issues/207

**Phases Completed:** 1 of 1
1. Phase 1: One rule in one helper, its exact tests and the callers.

**The rule:**
- A round runs two small inputs, then one large input, then two small inputs.
- The ratio of a round is the large time over the sum of the small times. Linear work gives 1 and quadratic work gives 4.
- The median ratio of five rounds must be under 2. No round runs again.
- Only `time.thread_time()` measures. A large run of 30 s fails at once.
- A short input doubles until a small run takes 2 ms, at most 8 times. A call with `fast_is_linear` states why it needs no longer input.

**All Files Created/Modified:**
- `memory/tests/_cpu_ratio.py`
- `memory/tests/test_cpu_ratio.py`
- `memory/tests/test_content_filters.py`
- `memory/tests/test_skill_load_blocks.py`
- `memory/tests/test_memory_query_construction.py`
- `memory/tests/test_text_scrub_shapes.py`
- `CHANGELOG.md`

**Key Functions/Classes Added:**
- `Growth`, `measure` and `assert_grows_linearly` in `memory/tests/_cpu_ratio.py`. `assert_scales_linearly` keeps its name and its signature.
- `settle`, `grows_linearly`, `scaling_measure` and `calibrated_count` are gone.

**Test Coverage:**
- `tests/test_cpu_ratio.py`, `test_content_filters.py`, `test_skill_load_blocks.py`, `test_memory_query_construction.py` and `test_public_surface_hygiene.py`: 466 passed.
- `tests/test_text_scrub_shapes.py`: 263 passed. `test_text_scrub_tokens.py`: 151 passed. `test_text_scrub_escapes.py`: 532 passed.
- On a tree merged with `develop` at `3039e39`: `test_text_scrub_dots.py` 697 passed, escapes and tokens 683 passed, shapes and forms 636 passed.
- `ruff check`, `ruff format --check` and `mypy` pass.
- 13 changed copies of the code (mutants) each fail at least one exact test. Among them: the median becomes the lowest, the limit becomes 8, the small side takes one run, and a short input does not grow.
- On a loaded macOS machine, each of two quadratic controls failed the check 50 of 50 times, twice. The lowest ratio was 3.15.
- On the same machine, five linear cases passed 50 of 50 times. The highest ratio was 1.13.

The full suite is left to the CI of the pull request.

**Limits of the rule:**
- A change of speed of less than 2 times cannot change the verdict of exactly linear or exactly quadratic work.
- The other limits come from a model of a slow machine with fast moments. They are not measurements.
- One fast moment changed no verdict, over 8,000 starts and lengths at 1.9, 2.1, 2.65 and 4 times speed.
- Fast moments that repeat changed no verdict at 1.9 and 2.1 times, over 8,640 models for each.
- At 2.65 times, 10 of 8,640 models failed linear work and 32 passed quadratic work.
- At 4 times, 88 models failed linear work and 165 passed quadratic work.
- The largest change of speed in the recorded failures was about 2.65 times.
- As before, growth with an exponent of 1.5 or more fails, and smaller growth passes.
- `fast_is_linear` rests on an assumption about the input: superlinear work on it cannot run under 2 ms.

**Run time:**
- The CPU time of the changed and affected test files fell from 273 s to 151 s on the same machine.
- `test_content_filters.py` rose from 5 s to 29 s, A scan that takes 2 ms or more now runs five rounds of four small runs and one large run.
- Under load, one new case took up to 5.6 s of wall time (1.6 s of CPU time): a module scan of a hostile text.
- Three older cases with large inputs take 6 to 9 s of CPU time each, about 20 to 40 percent more than before.

**Notes**
- The measurements of the failed runs hold only the fastest times. A test models a machine that gives those times under the old rule, and the new rule passes linear work on that model.

**Follow-ups:**
None.
