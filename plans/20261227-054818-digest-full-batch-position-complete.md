## Plan Complete: Move the read position past a full digest batch

A full batch now stores its last digest as the read position. A batch that stays unconsumed no longer holds the read of the older digests. The PR is https://github.com/pythonlessons/memtrunk/pull/273.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/242

**Phases Completed:** 1 of 1
1. ✅ Phase 1: Store the last digest of a full batch as the position

**All Files Created/Modified:**
- `memory/memtrunk_memory/ingestion/mining_spend.py`
- `memory/tests/test_held_digest_mining.py`
- `memory/README.md`
- `CHANGELOG.md`

**Key Functions/Classes Added:**
- None. `minable_digests` changed.

**Behavior change**
- A digest that a full batch moves past now waits until the read returns to the oldest digest. Before, the next tick read it again.

**Reviews**
- Phase review: APPROVED, with two MINOR text gaps. Both are fixed.
- Final review: APPROVED, with one MINOR text gap. It is fixed, and the same reviewer approved the fix.

**Evidence for the `Fixed` entry**
- `git show origin/develop:memory/memtrunk_memory/ingestion/mining_spend.py` line 140 is `_resume_after = start if len(batch) >= limit else after`.
- With that file, the two new or changed tests failed. The new test never got the held digests into a batch.

**Test Coverage:**
- Total tests written: one new test and one rewritten test.
- Run in `memory/`: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_held_digest_mining.py tests/test_mining_spend.py tests/test_consolidation_statement_timeout_pg.py`: 44 passed, 30 skipped, exit 0.
- The 30 skipped tests need a live PostgreSQL.
- Run in `memory/`: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` passed, exit 0.
- Run in `memory/`: `python -m mypy memtrunk_memory ../memtrunk_launcher` found no issues, exit 0.
- Run in `embedder/`: `python -m pytest -p no:cacheprovider -q tests/test_public_surface_hygiene.py`: 31 passed, exit 0.
- Left to CI: the full `memory` and `embedder` suites, and the PostgreSQL tests (job `memory-postgres`).

Test gate: targeted (2 tests), full suite left to the MR pipeline
- Selected tests: `tests/test_held_digest_mining.py` and `tests/test_consolidation_statement_timeout_pg.py`. The selector chose them for the diff.
- `tests/test_mining_spend.py` also ran, because the phase `CHECK:` line names it.

Revision cycles: 0

Reflection rows written: 0

**Lessons and skill candidates**
- None.

**Left on the machine**
- Nothing on purpose. The teardown removes the task worktree after the merge.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Without the periodic worker, an unconsumed full batch blocks newer digests | debt | LOW | guarded | `memory/memtrunk_memory/ingestion/mining_spend.py:113` | `memory/memtrunk_memory/ingestion/mining_spend.py` | not filed: low risk |
| A tick can mine nothing after a full batch that held the last digest | debt | LOW | guarded | `memory/memtrunk_memory/ingestion/mining_spend.py:121` | `memory/memtrunk_memory/ingestion/mining_spend.py` | not filed: low risk |
| The rule text named only digests that a stage skips | doc | LOW | agent-ok | `memory/memtrunk_memory/ingestion/mining_spend.py:100` | `memory/memtrunk_memory/ingestion/mining_spend.py` | fixed in this run |
| The service README did not state the rule for a full batch | doc | LOW | agent-ok | `memory/README.md:718` | `memory/README.md` | fixed in this run |
| The README words "this limit" had an unclear reference | doc | LOW | agent-ok | `memory/README.md:723` | `memory/README.md` | fixed in this run |
