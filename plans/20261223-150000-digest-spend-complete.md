# Completion report: charge every paid call of a digest that fails or rolls back

**Plan:** `20261223-150000-digest-spend-plan.md`
**Branch:** fix/digest-spend-rollback
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/112
**Test gate:** targeted. The full suite and the PostgreSQL tests are left to the CI of the pull request.

## Result

- A rollback keeps the charge of the duplicate check call (issue 96). This holds for the digest, the report facts, the turn facts and the mining group.
- A digest that stalls, reaches its time limit, waits for a retry, gets a refused reply or is cancelled charges its recorded calls (issue 101).
- A digest that failed before any call charges nothing. A refused connection counts as zero.
- The fallback summarizer stops at its cap after failed paid digests.
- A digest that is discarded because an erase removed a shown fact charges each paid call one time.
- No migration and no new setting.

## Evidence

- `test_failed_digest_spend.py`: 57 passed. `test_digest_spend_accumulator.py`: 77 passed. The tests read the stored daily value.
- The tests of the failure and rollback paths fail without the change. The others are guards, and a mutant makes each of them fail.
- `test_erase_of_a_shown_fact.py`: 65 passed after the merge of `develop`.
- `test_consolidation_lookahead.py`: 31 passed.
- `ruff check` and `mypy` pass.

## Review

The first review found no double charge. It asked for these changes, and all are done:

- A cancel or a deadline after the commit must not reset a finished job.
- A cancel during a charge write must not lose the charge.
- A test must cover two or more unused calls ahead.

The verdict of the second review is in a comment of the pull request.

Revision cycles: 1

## Known limits

- A process that ends between the end of the transaction and the write of the charge loses that charge.
- When the cost of a call is unknown, the charge is at least the estimate of the digest, not the sum of all calls.
- When a deadline ends a digest after its commit, the worker still logs a stall or a failure.
- The fact and procedure extraction calls of the mining stage charge nothing. Issue 114 covers it.
