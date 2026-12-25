## Plan: Refuse a non-boolean embedder field in the health answer

The embedder check of the scale benchmark tests the `embedder` field of `/healthz` for truthiness only. A string such as `"false"` counts as a loaded model. The check will refuse a value that is not a boolean, with a clear error.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/190
**Worktree:** `.claude/worktrees/scale-bench-embedder-bool`
**Branch:** `fix/scale-bench-embedder-bool`

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Current line counts**
- `memtrunk_benchmarks/_embedder_check.py`: 107 lines.
- `memory/tests/test_scale_bench_embedder_check.py`: 162 lines.

**Assumptions**
- A value that is present and is not `true` or `false` is wrong. This includes `null`, a string, a number, a list and an object.
- An absent `embedder` field keeps the old behavior. The check reports that no embedding model is loaded, or waits while the state says `loading` or `failed`.
- The check refuses a wrong value at once. It does not wait for a model load.

**Phases (1)**
1. **Phase 1: Clear error for a non-boolean embedder field**
    - **Objective:** Raise `BenchmarkError` when the `embedder` value is not a boolean.
    - **Risk:** LOW
    - **Files-touched:**
        - `memtrunk_benchmarks/_embedder_check.py`
        - `memory/tests/test_scale_bench_embedder_check.py`
        - `CHANGELOG.md`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - A non-boolean `embedder` value gives a `BenchmarkError` that names the `embedder` field.
        - The test file has cases for the new error. These cases fail on the old code.
        - `CHECK:` `MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_scale_bench_embedder_check.py` in `memory/`. `EXPECT:` exit 0.
        - `CHECK:` `.venv/bin/ruff check --config pyproject.toml ../memtrunk_benchmarks/_embedder_check.py tests/test_scale_bench_embedder_check.py` in `memory/`. `EXPECT:` exit 0.

## Phase outcomes
- Phase 1: APPROVED by the full phase review. The guard is in `_health_after_load`. The test file has 195 lines. No open issue.
