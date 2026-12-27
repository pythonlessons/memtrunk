## Plan Complete: End-to-end retrieval run with the gate on

A memory test now runs the retrieval runner through `run.sh` with the recall gate on. The test shows result rows that the gate drops. No production code changed.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/224
**PR:** https://github.com/pythonlessons/memtrunk/pull/282
**Branch:** test/gate-on-retrieval-run

**Phases Completed:** 1 of 1
1. Gate-on retrieval run test. The phase review and the final review ended APPROVED.

**All Files Created/Modified:**
- `memory/tests/test_benchmark_gate_run.py`
- `memory/tests/conftest.py`
- `CHANGELOG.md`
- `plans/20261227-120319-gate-on-retrieval-run-plan.md`

**Key Functions/Classes Added:**
- `test_the_gate_changes_a_row_of_a_retrieval_run`

**How the gate changes the result**
- The test runs the preset `retrieval-gate-on` and the preset `retrieval-gate-off`. Neither run is a smoke run.
- With the gate on, only the sessions that match the question come back. With the gate off, all sessions come back.
- A stub model, a stub gate artifact and a stub `sha256sum` live only in the temp folder of the test.
- The stub `sha256sum` turns off the dataset hash check for this test only. The size check stays active. The reviewer accepted this.

**Test Coverage:**
- Total tests written: 1
- Run: `python -m pytest tests/test_benchmark_gate_run.py -q -p no:cacheprovider` in `memory/`: 1 passed, exit 0.
- Run: the final review ran the same test with a gate that keeps every row: 1 failed, exit 1.
- Run: `tests/test_slow_fixture_limits.py` in `memory/`: 49 passed, exit 0.
- Run: `python -m pytest -q tests/test_public_surface_hygiene.py` in `embedder/`: 31 passed, exit 0.
- Run: `ruff check` and `mypy` on `memtrunk_memory` and `memtrunk_launcher`: exit 0.
- Left to CI: the full memory suite and Python 3.12 and 3.13 (job `memory`).
- Not run: a venv with the real `fastembed` package.

Test gate: targeted (1 tests), full suite left to the MR pipeline
- Chosen test: `memory/tests/test_benchmark_gate_run.py`. The selector chose it because the change adds it.
- Uncovered path: `memory/tests/conftest.py`. The job `memory` in `.github/workflows/ci.yml` runs on `pull_request`.
- The line of the job is `python -m pytest -n "${PYTEST_WORKERS:-auto}" --dist=worksteal -p no:cacheprovider -q`. The final reviewer confirmed it.

Revision cycles: 0

Reflection rows written: 0

**Lessons and skill candidates**
- None.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A test timeout does not stop the detached chain of a benchmark run | debt | LOW | agent-ok | `memtrunk_benchmarks/run_qa.sh:175` | `memtrunk_benchmarks/run_qa.sh:175` | not filed: low risk |
