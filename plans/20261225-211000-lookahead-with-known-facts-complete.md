# Completion report: early digest calls while known facts are on

**Plan:** `20261225-071000-lookahead-with-known-facts-plan.md`
**Branch:** feat/lookahead-with-known-facts
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/204

Test gate: targeted (the files below), full suite left to the CI of the pull request.

## Result

`consolidationLookahead` now starts digest calls early also while the prompt shows known facts, which is the default. A large import of old sessions can then use several calls of one user at a time.

- **The stored result stays right.** An earlier session of the batch can correct a fact that an early prompt showed. So the store transaction reads the consent, the sources and the facts again before its first insert. It compares the ids and the texts in order.
- **A changed fact drops the early result.** The job charges that call one time and makes one normal call. It makes none after a withdrawn consent, after an erase or at the daily cap.
- **The consent is read right before each send of an early call.** Such a call can wait long for a slot or for the rate limit. When the consent is off or unread, no summarizer gets the prompt of that call, also not the next one of the chain. The normal call of a job keeps its gate read as before.
- **A failed check read** also drops the result and does not fail the job.
- **A log line for each batch** counts the early results that were used and dropped, with the reasons and no text.

The default stays 1. No migration and no new setting.

## What a value above 1 stores

It stores what a run stores that handles the sessions of a user one after another in claim order. A value of 1 does this only with `consolidationMaxConcurrency` set to 1. With more, the sessions of one user already run together today.

## Evidence

Each finding about the behavior of the code has a test in the pull request.

| Files | Result |
|---|---|
| `test_lookahead_early_call.py`, on an earlier commit | 16 passed, exit 0 |
| The same file with `test_consolidation_lookahead.py`, on an earlier commit | 41 passed, exit 0 |
| `test_lookahead_known_facts.py`, on an earlier commit | 23 passed, exit 0 |
| `test_failed_digest_spend.py`, `test_same_session_known_facts.py`, `test_erase_of_a_shown_fact.py`, on an earlier commit | 161 passed, exit 0 |
| `test_consolidation_statement_timeout_pg.py` on PostgreSQL, on an earlier commit | 14 passed, exit 0 |

- Each guard has a red control that makes a test fail.
- The author and the reviewer compared the stored rows of the values 1 and 4 on random batches, with a stub that depends on the prompt.
- `ruff check` and `mypy` pass on the last commit.

No local run of these files on the last commit was done when this report was written. They are left to the CI, as the full suite is.

## Review

An independent reviewer read the change three times. The first two verdicts were NEEDS_REVISION, with two major findings and then one. All are fixed. The third verdict was APPROVED. The pull request holds the verdict for the last commit.

Revision cycles: 2

Reflection rows written: 1

## Known limits

- A value above 1 can cost a few more calls, because a dropped early call is paid.
- Near the daily cap, the cost of a dropped call can stop a later job earlier.
- When an admin changes the known facts settings during a batch, an early result is dropped and the call is made again with the new settings.
- PostgreSQL can order two equally similar facts in another way. This costs one more call and stores nothing wrong.
- The benchmark runner still needs known facts off for a lookahead.
- Nobody tested a real model or two full worker processes.
