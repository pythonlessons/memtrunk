## Plan Complete: Check the embedder URL and the health answer fields

The embedder check of the scale benchmark now gives a clear error for a malformed URL. It also gives a clear error for a health answer with a missing or wrong field. Both changes are in one pull request.

**Issues:**
- https://github.com/pythonlessons/memtrunk/issues/179
- https://github.com/pythonlessons/memtrunk/issues/180

**Pull request:** https://github.com/pythonlessons/memtrunk/pull/189

**Phases Completed:** 1 of 1
1. Phase 1: Clear errors for a bad URL and a bad health answer. Review: APPROVED.
2. Final whole-task review: APPROVED.

**Files changed:**
- `memtrunk_benchmarks/_embedder_check.py`
- `memory/tests/test_scale_bench_embedder_check.py`
- `CHANGELOG.md`

**Behavior:**
- A URL that `httpx` rejects gives `MEMORY_EMBEDDER_URL or a proxy variable is not a valid URL`. The message quotes no value.
- `model` must be a string with at least one character.
- `version` and `rerankerModel` must be a string, `null` or absent. The check reads `rerankerModel` only with the reranker on.
- A valid answer gives the same result as before.

**Review findings:**
- One MINOR item: a bad proxy variable reached the URL message. The message now names a proxy variable too.

**Test coverage:**
- The test file has new cases for the URL, each bad field and the optional fields.
- The new error cases fail on the old code.
- Each new guard has a mutant that makes a test fail.

Test gate: targeted (127 tests), full suite left to the MR pipeline

- Selected test: `memory/tests/test_scale_bench_embedder_check.py`.
- Phase check tests: `test_public_benchmarks.py`, `test_public_surface_hygiene.py` and `test_reserved_name_hygiene.py` in `memory/tests/`.
- Reason: the project declares `Test gate: targeted` and a CI pipeline.
- `ruff` and `mypy` passed.

**Knowledge base:** No update. The project has no knowledge base folder, and no structure changed.

**Lesson candidate (not recorded in the lessons file):**
- The public surface test reads tracked plan files. A targeted run selects no test for a plan file, so run that test after you add one.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| The scale benchmark accepts a non-boolean embedder field in the health answer | bug | LOW | guarded | `memtrunk_benchmarks/_embedder_check.py:95` | ghcp-dedupe-b7d5cc6978e6 | https://github.com/pythonlessons/memtrunk/issues/190 |
