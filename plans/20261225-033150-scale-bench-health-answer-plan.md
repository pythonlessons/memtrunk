## Plan: Check the health answer of the scale benchmark

The scale benchmark gets a clear error for a health answer that is not a JSON object. Committed tests cover that error and the wait for the embedder load. The health check moves to its own module first, because `scale_bench.py` is over the file size limit.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/174
**Batch:** https://github.com/pythonlessons/memtrunk/issues/107, https://github.com/pythonlessons/memtrunk/issues/174
**Worktree:** `.claude/worktrees/scale-bench-health-answer`
**Branch:** `fix/scale-bench-health-answer`

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Current line counts**
- `memtrunk_benchmarks/scale_bench.py`: 964 lines. It only shrinks.
- `memory/tests/test_public_benchmarks.py`: 1000 lines. It does not change.

**Assumptions**
- The batch needs one PR. So the pure move and the behavior change are two commits in one PR.
- The new tests go to a new file, because the old test file is over the hard limit.

**Phases**
1. **Phase 1: Move the embedder check to its own module**
    - **Objective:** Move the health check code out of `scale_bench.py` with no behavior change.
    - **Risk:** LOW
    - **Files-touched:**
        - `memtrunk_benchmarks/scale_bench.py`
        - `memtrunk_benchmarks/_embedder_check.py` (new)
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - `BenchmarkError`, `EmbedderService`, both time limits, `_health_after_load` and `check_embedder_service` live in the new module.
        - `scale_bench.BenchmarkError`, `scale_bench.EmbedderService` and `scale_bench.check_embedder_service` still resolve.
        - The moved code is the same as before.
        - `scale_bench.py` has fewer than 964 lines.
        - CHECK: from `memory/`: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -n 2 -p no:cacheprovider -q tests/test_public_benchmarks.py`
        - EXPECT: exit 0.
    - **Tests to Write:** none. The existing tests prove the move.
    - **Steps:**
        1. Run the benchmark tests before the move.
        2. Move the code and import the three public names in `scale_bench.py`.
        3. Run the tests and the lint gates. Atlas commits after the review.
2. **Phase 2: Reject a health answer that is not an object, and test the wait**
    - **Objective:** Give a clear error for such an answer and cover the wait for the load.
    - **Risk:** LOW
    - **Files-touched:**
        - `memtrunk_benchmarks/_embedder_check.py`
        - `memory/tests/test_scale_bench_embedder_check.py` (new)
        - `CHANGELOG.md`
    - **Parallel-safe:** no, depends on phase 1
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - A `/healthz` answer that is a list, a string, a number or `null` raises `BenchmarkError`. The message names `/healthz` and says that the answer is not a JSON object. A test covers each case (issue 174).
        - A mocked service answers failed, loading and then loaded, and the check returns the service (issue 107).
        - A service that never loads stops the check at the limit, with a fake clock. The error names the last state (issue 107).
        - The state `disabled` and an answer without `embedderState` stop the check at once (issue 107).
        - A mutant that reads `/healthz` only once makes a new test fail.
        - A mutant without the object check makes a new test fail.
        - `CHANGELOG.md` has one entry under `## [Unreleased]`.
        - CHECK: from `memory/`: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -n 2 -p no:cacheprovider -q tests/test_scale_bench_embedder_check.py tests/test_public_benchmarks.py`
        - EXPECT: exit 0.
    - **Tests to Write:**
        - `test_health_answer_that_is_not_an_object_gives_a_clear_error`
        - `test_check_waits_until_the_model_loads`
        - `test_check_stops_at_the_load_limit_and_names_the_last_state`
        - `test_check_does_not_wait_when_no_load_is_pending`
    - **Steps:**
        1. Write the failing test for the non-object answer.
        2. Add the check in `_health_after_load`.
        3. Add the wait tests and prove them with the two mutants.
        4. Add the changelog entry. Run the tests and the lint gates. Atlas commits after the review.

**Phase outcomes**
- Phase 1: APPROVED. `scale_bench.py` went from 964 to 887 lines. `_embedder_check.py` has 89 lines. No open issue. Tests must patch `_embedder_check`, not `scale_bench`.
- Phase 2: APPROVED. A health answer that is not an object now raises `BenchmarkError`. The new test file has 8 cases. The reviewer asked for one test fixture fix, which is in the commit.
- Final whole-task review: APPROVED.

**Risks/Followups**
- `check_embedder_service` reads `health["model"]` with no check, so an answer with no `model` raises `KeyError`. This is outside both issues (`memtrunk_benchmarks/_embedder_check.py`).
