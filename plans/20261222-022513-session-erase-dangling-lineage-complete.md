**Issue:** https://github.com/pythonlessons/memtrunk/issues/61

# Completion report: session erase after retention or a large digest

The fix is complete and in PR https://github.com/pythonlessons/memtrunk/pull/68. A later repair made the parent rule strict again for derived rows and relations.

## Change

- A row of the erased sessions can now name a deleted parent. An existing parent outside the delete set still refuses the erase.
- A row that only the lineage reaches, and each relation, must name only rows in the delete set.
- One size budget for each lineage query replaces the limit of 8192 characters for each row.
- A source id outside 1 to 2147483647 now refuses the erase.
- No migration and no version bump.

## Files

- `memory/memtrunk_memory/repositories/session_erasure.py`
- `memory/tests/test_session_erasure_lineage.py`
- `memory/tests/test_memory_retention_pg.py`
- `CHANGELOG.md`

## Review

- The phase review found one missing test for the batch loop. Revision cycle 1 added it.
- The final review of the integrated diff of the first design is APPROVED.
- After that review, a merge of `develop` added changes to a changelog entry, a test file and two plan files. The merge had no conflict.

## Tests

Test gate: targeted (7 tests), full suite left to the MR pipeline

Reason: the project declares `Test gate: targeted` and has a CI pipeline.

The selection was:

- `tests/test_agent_report_facts.py`
- `tests/test_extension_registration_and_erasure.py`
- `tests/test_memory_outcome_instrument_v2.py`
- `tests/test_memory_retention_pg.py`
- `tests/test_session_erasure_lineage.py`
- `tests/test_session_memory_archive_erasure.py`
- `tests/test_subagent_turn_facts.py`

I also ran three guard tests: the reader census, the injection query isolation and the package self-containment tests.

- Result on the merged tree: 3057 passed, 31 skipped.
- `tests/test_memory_retention_pg.py` on a temporary PostgreSQL container: 14 passed.
- `ruff check` and `mypy`: passed.

## Repair after review

An independent review returned CHANGES REQUIRED. The first design ignored a missing parent for every row. SQLite can reuse a deleted id, so the erase could delete an older fact or relation that does not belong to the session.

- Three tests with real id reuse on a SQLite file fail on `5207b614a` and pass now.
- The session erase still succeeds after retention and for a digest over 1500 turns.
- A session with a linked fact or relation that names a deleted parent still refuses. This limit stays until issue 70 is fixed.
- The results in the Tests section describe the first design.
- On the repaired head, 12 test files that exercise session erasure gave 568 passed, none skipped. `tests/test_package_self_contained.py` gave 2669 passed, 17 skipped. `tests/test_memory_retention_pg.py` gave 14 passed on PostgreSQL 16.
- A second independent review found the repaired code correct and asked for text corrections.

## CI

- All memory jobs, the smoke jobs and the secret scan passed on the first run of the first design.
- The `embedder` job failed in `scripts/audit_gate.py`: `pillow 13.0.0 CVE-2026-137940 (fix: none)`. This PR changes no embedder file. Issue 71 is fixed on `develop`, and the branch holds that fix after a merge.

## Merge

The first run did not merge, because the issue risk is HIGH. The owner then authorized the merge. It needs an approving review and green CI on the repaired head.

## Follow-ups

| Item | Type | Risk | Autonomy | Issue | Dedupe key |
|---|---|---|---|---|---|
| Erase refuses a session over the row or edge cap | bug | HIGH | guarded | https://github.com/pythonlessons/memtrunk/issues/69 | ghcp-dedupe-c15e994f5e0e |
| SQLite can reuse an id that stale sources name | bug | MEDIUM | guarded | https://github.com/pythonlessons/memtrunk/issues/70 | ghcp-dedupe-3ef7cdc53185 |
| Embedder audit gate fails on a pillow advisory | decision | MEDIUM | owner | https://github.com/pythonlessons/memtrunk/issues/71 | ghcp-dedupe-8cfb6c394d43 |
