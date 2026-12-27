# Completion report: split a digest chunk when the model answer is cut

**Issue:** https://github.com/pythonlessons/memtrunk/issues/262
**Plan:** `20261226-160000-digest-split-on-cut-answer-plan.md`
**Branch:** fix/digest-split-on-cut-answer

Test gate: targeted (85 tests), full suite left to the CI of the pull request.

## Result

1. **A cut answer splits the chunk.** The engine digests each half and merges the two digests into one. No request asks for more output than the first one.
2. **The cut keeps the context.** The second half reads the last 2,000 characters before the cut as context. It reads the facts and procedures of the first half as known facts.
3. **One long message splits inside its text.** The scrub and the escape of tags run before the cut.
4. **The requests have a limit.** One chunk sends at most 8 requests to one model, with the stricter retry. A part under 8,000 characters does not split.
5. **A failed half of several turns** keeps the other half. A later run takes the turns of the failed half. A failed part of one turn fails the whole chunk.
6. **The daily cap counts before a further request goes out.** The request reserves its estimate with one guarded write.
7. **A cap stop waits for the next UTC day,** also when the run stored a part. New turns of the session do not end the wait.
8. **A database error in the reservation is a fault of the job.** It is no cap stop, and no further request goes out.
9. **The digest checks each claim that a conversation brings in the form of a stored fact.** The check takes linear time.

There is no migration and no new setting.

## Change at the daily cap

- The plan asked for the same requests when no answer is cut. This holds while the cap has room.
- At the cap, the stricter retry of a weak answer is now refused. The job then stores nothing and waits until the next UTC day.
- Before this change, that retry went out.

## Evidence

The tests ran in `memory/` with `MEMTRUNK_MEMORY_EXTENSIONS=off`.

| Run | Result |
|---|---|
| The 85 selected test files on the last code commit, `python -m pytest -n 3 --dist=worksteal -p no:cacheprovider -q`, part 1 | 1,276 passed, 157 skipped, exit 0 |
| The same, part 2 | 1,275 passed, 90 skipped, exit 0 |
| `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` | passed, exit 0 |
| `python -m mypy memtrunk_memory ../memtrunk_launcher` | no issue, exit 0 |
| The full memory suite in three parts, on an earlier commit before the review repairs | 11,394 passed, 261 skipped, each exit 0 |
| `bash scripts/wheel_smoke.sh` on the branch merged with `develop` | `WHEEL SMOKE OK`, exit 0 |
| Upgrade of a SQLite store that 0.9.1 from PyPI filled, then the wheel of the merged branch | exit 0 |

- The upgrade kept the stored rows. The column `placedProject` was present. Recall gave the old turns and a new turn. The check used the fake embedder.
- The test with a slow model fails with the split off.
- The skipped tests and the PostgreSQL job are left to the CI.
- No real model ran.
- The local selection names no test for `memory/memtrunk_memory/ingestion/digest_coverage.py`. The job `memory` in `.github/workflows/ci.yml` runs on each pull request. Its step `Tests (SQLite)` runs `python -m pytest -n "${PYTEST_WORKERS:-auto}" --dist=worksteal -p no:cacheprovider -q`.

**Evidence for the Fixed entries of the split and the cap.** The faults are on `develop`:

- `memory/memtrunk_memory/ingestion/summarizer.py:1300` doubles the limit of a cut digest answer. `memory/memtrunk_memory/clients/llm_client.py:42` holds the limit of 60 seconds.
- `memory/memtrunk_memory/ingestion/consolidation.py:1642` reserves one estimate for each job. No code checks the cap between two requests of that job.

## Known limits

- A cap stop leaves turns unread. On a later day, other jobs can spend the cap of the fallback summarizer first. The HTTP service then gives those turns a digest with no facts, for a user with no stored digest summarizer. No later run reads those turns.
- The first request of a chunk is checked before its job, with an estimate of the job. So a job can pass the cap by the error of that estimate.
- The first request to a further model of the summarizer chain has no reservation.
- A database error after a paid chunk loses that paid digest. A later run pays for it again.
- A stored part that waits has no stored defer reason.
- The claim check can refuse a true claim.
- A cancel while a connection opens keeps the reservation, because the client cannot know if the request left.
- `consolidationStallTimeoutSec` has no lower bound in the package. With a value under 60 seconds, the queue can end a long request, as before.
- A consolidated benchmark run can give other digests than before, but only when a digest answer is cut.

## Review

| Round | Verdict |
|---|---|
| 1 | NEEDS_REVISION |
| 2 | NEEDS_REVISION: turns without facts near the fallback cap, a slow claim check, a database error read as a cap stop |
| 3 | NEEDS_REVISION: two rule faults in test files, no blocking fault in the product code |
| Delta check of the fixes of round 3 | APPROVED |

The fix pass after round 3 is one more than the retry limit of the workflow allows.

Revision cycles: 3

Reflection rows written: 3

## Follow-ups

| Item | Result |
|---|---|
| A reservation for the first request to a further model | not filed: no standing authorization |
| A test for one condition of the subagent fact check | not filed: low risk |
