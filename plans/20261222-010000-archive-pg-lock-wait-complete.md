# Completion report: the archive erase test sees a late lock waiter

**Issue:** https://github.com/pythonlessons/memtrunk/issues/59
**PR:** https://github.com/pythonlessons/memtrunk/pull/63

## Result

- The wait helper reads the lock state in a new transaction on each poll.
- It accepts only a statement that the backend of the archiving batch blocks.
- No production code changed.

## Proof

- With each erase started 1 second late, the old helper failed both cases. The new helper passed both.
- Each mutant of the protected guard made at least one case fail.
- The full test file passed with no skip on PostgreSQL 16 with pgvector.

## Review

- The first review asked for a narrower cause statement. The old helper misses only a connection that opens after its first read.
- The comment, the plan and the PR text now say this.

## Test gate

Test gate: targeted (the changed test file), full suite left to the PR pipeline.

## Follow-ups

None for this change. The CI log of the original failure was not read, so the link to it is an inference.
