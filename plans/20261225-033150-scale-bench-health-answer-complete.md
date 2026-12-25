## Plan Complete: Check the health answer of the scale benchmark

The scale benchmark now gives a clear error for a health answer that is not a JSON object. Committed tests cover that error and the wait for the embedder load. The health check moved to its own module first.

**PR:** https://github.com/pythonlessons/memtrunk/pull/178

**Issues resolved**
- https://github.com/pythonlessons/memtrunk/issues/174
- https://github.com/pythonlessons/memtrunk/issues/107

**Phases Completed:** 2 of 2
1. Move the embedder check to `_embedder_check.py`. Review: APPROVED.
2. Reject a health answer that is not an object, and test the wait. Review: APPROVED.

The final review of the whole diff: APPROVED.

**Files created or changed**
- `memtrunk_benchmarks/_embedder_check.py` (new)
- `memtrunk_benchmarks/scale_bench.py` (964 to 887 lines)
- `memory/tests/test_scale_bench_embedder_check.py` (new, 8 test cases)
- `CHANGELOG.md`

**Deviation**
- The file size rule asks for a behavior change in a separate PR. This run has one PR, so the move and the fix are separate commits.

Test gate: targeted (2 tests), full suite left to the MR pipeline

- `memory/tests/test_public_benchmarks.py`
- `memory/tests/test_scale_bench_embedder_check.py`
- Reason: the selection tool reports that these two files cover the diff.
- Result: 88 passed. `ruff`, `mypy` and `scale_bench --smoke` passed.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| The scale benchmark reads fields of the health answer with no check | bug | LOW | guarded | `memtrunk_benchmarks/_embedder_check.py:88` | ghcp-dedupe-949f882f4d34 | https://github.com/pythonlessons/memtrunk/issues/179 |
| The scale benchmark shows a traceback for a malformed embedder URL | bug | LOW | guarded | `memtrunk_benchmarks/_embedder_check.py:78` | ghcp-dedupe-38ca863da02b | https://github.com/pythonlessons/memtrunk/issues/180 |

**Lesson candidate (not saved, because the run is unattended)**
- A test of `check_embedder_service` must remove `MEMORY_EMBEDDER_AUTH_TOKEN`. If it does not, a failed assertion can print a real token.

**Knowledge base**
- This run changed no knowledge base file, because the project has none.

**Pipeline**
- The first run of the report commit failed one public surface test. The report named an internal folder. A reworded line fixes it.
