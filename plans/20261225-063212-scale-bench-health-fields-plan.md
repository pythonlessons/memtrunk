## Plan: Check the embedder URL and the health answer fields

The embedder check of the scale benchmark gets a clear error for a malformed URL. It also gets a clear error for a health answer with a missing or wrong field. One phase does both, because both changes are in `check_embedder_service`.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/179
**Batch:** https://github.com/pythonlessons/memtrunk/issues/179, https://github.com/pythonlessons/memtrunk/issues/180
**Worktree:** `.claude/worktrees/scale-bench-health-fields`
**Branch:** `fix/scale-bench-health-fields`

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Current line counts**
- `memtrunk_benchmarks/_embedder_check.py`: 91 lines.
- `memory/tests/test_scale_bench_embedder_check.py`: 105 lines.

**Assumptions**
- `model` is required. It must be a string with at least one character.
- `rerankerModel` can be absent or `null`. The report then says `unknown`, as before. The check reads this field only when the reranker is on.
- `version` can be absent or `null`, as before.
- The embedder service sends `model` as a string, `rerankerModel` as a string or `null` and `version` as a string.
- An error message never holds the URL or the text of the URL error, because a URL can hold a password.

**Phases (1)**
1. **Phase 1: Clear errors for a bad URL and a bad health answer**
    - **Objective:** Replace the traceback and the unchecked reads with a `BenchmarkError`.
    - **Risk:** LOW
    - **Files-touched:**
        - `memtrunk_benchmarks/_embedder_check.py`
        - `memory/tests/test_scale_bench_embedder_check.py`
        - `CHANGELOG.md`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - `MEMORY_EMBEDDER_URL=http://127.0.0.1:abc` raises `BenchmarkError` with the reranker on and off. The message names `MEMORY_EMBEDDER_URL` and says that the URL is not valid. It does not hold the URL. A test covers it.
        - A health answer with `embedder` true and no `model` raises `BenchmarkError`. So does a `model` that is not a string or is empty. A test covers each case.
        - A `version` that is not a string and not `null` raises `BenchmarkError`. A test covers it.
        - With the reranker on, a `rerankerModel` that is not a string and not `null` raises `BenchmarkError`. A test covers it.
        - Each field error names `/healthz` and the field.
        - A valid answer gives the same result as before. This includes `rerankerModel` `null` or absent and `version` `null` or absent.
        - Each new guard has one mutant that makes a new test fail.
        - `CHANGELOG.md` has an entry under `## [Unreleased]`.
        - CHECK: from `memory/`: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -n 2 -p no:cacheprovider -q tests/test_scale_bench_embedder_check.py tests/test_public_benchmarks.py tests/test_public_surface_hygiene.py`
        - EXPECT: exit 0.
    - **Tests to Write:**
        - `test_malformed_url_gives_a_clear_error`
        - `test_health_answer_with_a_bad_field_gives_a_clear_error`
        - `test_health_answer_without_the_optional_fields_passes`
    - **Steps:**
        1. Write the failing tests.
        2. Catch `httpx.InvalidURL` and add the field checks.
        3. Prove each guard with a mutant.
        4. Add the changelog entry. Run the tests and the lint gates.

**Phase outcomes**
- Phase 1: APPROVED. A malformed URL and a bad `model`, `version` or `rerankerModel` field now raise `BenchmarkError`.
- The reviewer found one MINOR item. A bad proxy variable also reaches the URL handler. The message now names a proxy variable too.
