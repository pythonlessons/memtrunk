## Plan Complete: Raise the time limit for the slow benchmark fixtures

The tests that use the module fixtures `smoked` and `launched` now have a 300 second limit. All other tests keep their limit.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/83
**PR:** https://github.com/pythonlessons/memtrunk/pull/144

**Phases completed:** 1 of 1
1. Phase 1: Set a 300 second limit for the two slow fixtures.

**Files changed**
- `memory/tests/conftest.py`
- `memory/tests/test_slow_fixture_limits.py` (new)
- `CHANGELOG.md`

**What changed**
- A `pytest_collection_modifyitems` hook adds the limit. It matches the pair of module name and fixture name.
- A test with its own `timeout` marker keeps it.
- A new test fails when a listed module or fixture is renamed, or when an entry or the limit changes.

**Cause**
- Each fixture runs full benchmark smoke runs, one after the other.
- The limit of one test includes the setup of a module fixture. pytest keeps a fixture failure for all its users.
- The research found no large fixed wait to remove. So the run took a higher limit and not a cheaper fixture.

**Reviews**
- Phase review: APPROVED.
- Final review, cycle 1: NEEDS_REVISION. The changelog text claimed more than the code does.
- Final review, cycle 2: APPROVED. The run then applied its two one-word suggestions.

**Checks**
- Full memory suite on the merged tree, 4 workers: 15648 passed, 431 skipped, exit 0.
- `ruff check` and `mypy` passed.
- Protected-path check: exit 0.
- The full memory suite ran on this host. The embedder suite did not run here before the first push, because no embedder file changed. Its CI job then rejected an internal directory name in this report. The run removed that line.

Test gate: full (fallback: uncovered file `memory/tests/conftest.py`)

**Limits of this fix**
- A real hang in these tests now takes 300 seconds to fail.
- Other subprocess tests keep their limits. Issue 147 tracks them.
- The run did not reproduce the failure from the issue. The 300 second limit rests on the measured setup times and the 84 seconds in the issue.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Gate-on and gate-off smoke runs compute the same result | debt | LOW | guarded | `benchmarks/_shared/bench_run.py:267` | ghcp-dedupe-9e49c16b6f07 | https://github.com/pythonlessons/memtrunk/issues/145 |
| A launcher test leaves a stub `run.sh` process running | debt | LOW | guarded | `memory/tests/test_public_qa_shards.py:1053` | ghcp-dedupe-e177230c8b80 | https://github.com/pythonlessons/memtrunk/issues/146 |
| Other benchmark subprocess tests can still pass their limit | debt | LOW | guarded | `memory/tests/test_locomo_benchmark_run.py:58` | ghcp-dedupe-1c140683dc14 | https://github.com/pythonlessons/memtrunk/issues/147 |

**Lessons and skills**
- The unattended run skipped lessons capture and skill creation. It found no durable candidate.
