## Plan Complete: Refuse a non-boolean embedder field in the health answer

The embedder check of the scale benchmark now refuses an `embedder` field that is not a boolean. It raises `BenchmarkError` with a clear message.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/190
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/192

**Phases completed:** 1 of 1
1. Phase 1: Clear error for a non-boolean embedder field. Review: APPROVED.
2. Final whole-task review: APPROVED.

**Changed files:**
- `memtrunk_benchmarks/_embedder_check.py`
- `memory/tests/test_scale_bench_embedder_check.py`
- `CHANGELOG.md`

**Behavior:**
- A present value that is not `true` or `false` is refused. This includes `null`.
- An absent field has the same effect as before.
- The check refuses a wrong value at once. It does not wait for a model load.

**Test coverage:**
- The test file has new cases for the refused values, the refusal with no wait and the absent field.
- The 14 refusal cases fail on the old code.

Test gate: targeted (33 tests), full suite left to the MR pipeline

- Selected test: `memory/tests/test_scale_bench_embedder_check.py`.
- Other tests run: `test_public_benchmarks.py`, `test_public_surface_hygiene.py` and `test_reserved_name_hygiene.py` in `memory/tests/`.
- Reason: the project declares `Test gate: targeted` and a CI pipeline.
- `ruff` and `mypy` passed.

**Knowledge base:** No update. The project has no knowledge base folder, and no structure changed.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Memory: the health probe does not check the field types of an object answer | bug | LOW | guarded | `memory/memtrunk_memory/clients/embedder_control.py:77` | ghcp-dedupe-bab6dd300418 | https://github.com/pythonlessons/memtrunk/issues/175 |

The run added a comment to the existing issue. The new point is that the probe also tests the `embedder` field for truthiness only.
