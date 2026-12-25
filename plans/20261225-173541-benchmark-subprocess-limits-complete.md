## Plan Complete: Raise benchmark subprocess test limits and fix the h2 comment

Each test module that runs benchmark code in a subprocess now has a time limit of 300 seconds. The comment on the httpx dependency now states that only a test needs h2. The pull request is https://github.com/pythonlessons/memtrunk/pull/236. A person merges it, because `memory/pyproject.toml` is a protected path.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/147
**Batch:** https://github.com/pythonlessons/memtrunk/issues/147, https://github.com/pythonlessons/memtrunk/issues/220

**Phases Completed:** 1 of 1
1. Phase 1: Test limits and the dependency comment. The phase review and the final review returned APPROVED.

**All Files Created/Modified:**
- `memory/tests/conftest.py`
- `memory/tests/test_slow_fixture_limits.py`
- `memory/tests/test_locomo_benchmark_hardening.py`
- `memory/tests/test_locomo_benchmark_histogram.py`
- `memory/tests/test_locomo_benchmark_metrics.py`
- `memory/tests/test_locomo_benchmark_run.py`
- `memory/tests/test_public_benchmarks.py`
- `memory/tests/test_public_qa_consolidation.py`
- `memory/tests/test_public_qa_controls.py`
- `memory/tests/test_public_qa_reuse_launcher.py`
- `memory/tests/test_public_qa_shards.py`
- `memory/pyproject.toml`
- `CHANGELOG.md`

**Key Functions/Classes Added:**
- `BENCHMARK_SUBPROCESS_MODULES` and `BENCHMARK_SECONDS` in `memory/tests/conftest.py`. They replace `SLOW_FIXTURES` and `SLOW_FIXTURE_SECONDS`.

**Test Coverage:**
- Full memory suite with 2 workers, on the tree with `origin/develop` merged: 17802 passed, 635 skipped.
- `ruff check` and `mypy` pass.
- The rule tests fail when the module rule is removed.

Test gate: full (fallback: uncovered files `memory/pyproject.toml` and `memory/tests/conftest.py`)

**Notes**
- The set of module names is explicit. A person adds each new benchmark subprocess module to it.
- A hung benchmark test now fails after 300 seconds.
- The protected-path check matched `memory/pyproject.toml`.
- This repository has no registry or knowledge base to update.
- The first CI run failed in the public surface test, because this report held an internal folder name. A later commit removed it.
- The second CI run failed on one `memory (py3.12)` case, a CPU time ratio test of the text scrub. The change touches no scrub code. Issue 239 records it.
- Lessons capture and skill creation are off in an unattended run. There is no durable candidate.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Memory tests: short waits inside benchmark tests can still fail on a loaded machine | debt | LOW | guarded | `memory/tests/test_locomo_benchmark_hardening.py:206` | ghcp-dedupe-06e5cd416594 | https://github.com/pythonlessons/memtrunk/issues/237 |
| Stale comment on the global pytest time limit of the memory package | doc | LOW | guarded | `memory/pyproject.toml:57` | ghcp-dedupe-88c5ebeae408 | https://github.com/pythonlessons/memtrunk/issues/238 |
| A text scrub ratio test failed once on the Python 3.12 CI job | bug | LOW | guarded | `memory/tests/test_text_scrub_shapes.py:719` | ghcp-dedupe-edcfb04ac0e4 | https://github.com/pythonlessons/memtrunk/issues/239 |
| A turn facts stall test failed on develop with a wall clock bound | bug | LOW | guarded | `memory/tests/test_subagent_turn_facts.py:961` | ghcp-dedupe-b391c1fc73ba | https://github.com/pythonlessons/memtrunk/issues/240 |
