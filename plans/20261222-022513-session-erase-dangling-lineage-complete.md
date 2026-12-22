**Issue:** https://github.com/pythonlessons/memtrunk/issues/61

# Completion report: session erase after retention or a large digest

The fix is complete and in PR https://github.com/pythonlessons/memtrunk/pull/68. The PR is open and not merged. One CI job fails for a reason outside this diff.

## Change

- Only a parent that still exists outside the delete set now refuses the erase.
- One size budget for each lineage query replaces the limit of 8192 characters for each row.
- A source id outside 1 to 2147483647 now refuses the erase.
- A derived row whose other sources no longer exist is now erased with the session.
- No migration and no version bump.

## Files

- `memory/memtrunk_memory/repositories/session_erasure.py`
- `memory/tests/test_session_erasure_lineage.py`
- `memory/tests/test_memory_retention_pg.py`
- `CHANGELOG.md`

## Review

- The phase review found one missing test for the batch loop. Revision cycle 1 added it.
- The final review of the integrated diff is APPROVED.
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

## CI

- All memory jobs, the smoke jobs and the secret scan passed on the first run.
- The `embedder` job failed in `scripts/audit_gate.py`: `pillow 13.0.0 CVE-2026-137940 (fix: none)`. This PR changes no embedder file. The fix needs an owner decision, see issue 71.

## Merge

No merge. The issue risk is HIGH and the effective merge policy is `manual`.

## Follow-ups

| Item | Type | Risk | Autonomy | Issue | Dedupe key |
|---|---|---|---|---|---|
| Erase refuses a session over the row or edge cap | bug | HIGH | guarded | https://github.com/pythonlessons/memtrunk/issues/69 | ghcp-dedupe-c15e994f5e0e |
| SQLite can reuse an id that stale sources name | bug | MEDIUM | guarded | https://github.com/pythonlessons/memtrunk/issues/70 | ghcp-dedupe-3ef7cdc53185 |
| Embedder audit gate fails on a pillow advisory | decision | MEDIUM | owner | https://github.com/pythonlessons/memtrunk/issues/71 | ghcp-dedupe-8cfb6c394d43 |
| Review gap: a loop guard needs a truncating mutant | debt | LOW | guarded | comment on the framework issue tracker | ghcp-dedupe-8fc951d5e9c5 |

## Lesson candidate

A test for "over 1500 turns" needs high explicit ids. Ids that start at 1 stay under 8192 characters. I did not add it to the lessons file, because an unattended run does not write lessons.
