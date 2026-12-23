# Completion report: limits for the work of one recall

**Plan:** `20261223-160000-recall-limits-plan.md`
**Branch:** feat/recall-limits
**Risk:** HIGH. The owner merges the pull request.
Test gate: targeted, full suite left to the CI of the pull request

## Result

- Four opt-in settings exist: `memoryRecallMaxMs`, `memoryRecallStopOnDisconnect`, `memoryLexicalMaxTerms` and `memoryLexicalMaxRows`. No default sets a limit.
- With the defaults, the four settings start no timer, and the lexical SQL and its parameters stay the same. A comparison over 72 scopes found no difference.
- A recall that stops at a limit, or that a disconnect stops, writes no ledger entry, no injection event and no count, apart from the copy under Known limits.
- `app.py` has 39 fewer lines. No other large file grew.

## Decisions

- One helper holds the time limit for all entry points. The outer call of a task holds the timer. A task that starts inside it gets a limit of its own.
- `POST /mcp` does not watch the connection, because its tools can write.
- With the term cap on, `or`, quotes and minus signs lose their meaning. A query with no content word goes through unchanged.
- The row cap keeps the newest matching rows. Each filter runs before the cap.

## Load numbers

PostgreSQL 16 with 320,000 synthetic rows, 2 CPUs and the default pool of 5 and 5. The load called `recall()` directly on the commit `3db8de3`, with a stub embedder of 20 ms and no reranker. The 2 CPUs ran the database and the load. Both versions ran in turns on one busy host, so compare only values of the same row.

| Case | Without | With |
|---|---|---|
| Two equal versions, 10 at once, median | 10.4 s | 8.3 s |
| Defaults, `develop` and this change, 10 at once, median | 6.9 s | 7.9 s |
| Row cap 2,000 and 16 words, 1 at once, median | 1.03 s | 0.75 s |
| Row cap 2,000 and 16 words, 10 at once, median | 8.9 s | 10.5 s |
| Row cap 2,000 and 16 words, 50 at once, median and failed recalls | 31.6 s, 25 of 150 | 30.2 s, 16 of 150 |
| Recalls given up after 3 s, 50 at once, database CPU | 93.9 s for 750 requests | 9.5 s for 600 requests |

- **Lexical caps:** these recalls mostly have long queries that match nothing. The caps show no clear gain for them. The gain is in queries of one common word. The statement alone took 858 ms at the median and 6.4 s at most over all projects. With a cap of 2,000 it took 12 ms and 91 ms. The first 50 results then shared 40% with the uncapped result. A real recall stops this statement only after 1.5 s, and it then gets no lexical result.
- **Stop on disconnect:** the load tool cancelled `recall()` itself after 3 s, as the setting does. The setting was not part of this run. The database spent 125 ms for each recall that ran on, and 16 ms for each cancelled one. Most of the recalls that ran on failed later on this overloaded host.
- **Maximum time:** at 50 recalls at once and a limit of 6 s, with the lexical caps, each of the 422 recalls reached the limit and none returned a result. With no limit, 123 of 153 returned a result, with a median of 38.6 s. So this limit protects the server and does not add capacity. The docs say this.

## Evidence

- 17 test files on the merge commit `3db8de3`: 3649 passed, 21 skipped, exit 0. The two new files on the last code commit: 90 passed, exit 0.
- After the merge of the organization rule for shared projects (`34c3b2a`): 29 files for recall, sharing and isolation, 3900 passed, 21 skipped, exit 0. On PostgreSQL, `test_project_share_pg.py` 3 passed and `test_nearest_semantic_facts_pg.py` 24 passed, both exit 0.
- On PostgreSQL, a cancelled recall leaves no running lexical statement. EXPLAIN shows that the capped statement ranks at most the cap.
- Each limit and each isolation rule has a test that fails without the rule.
- `ruff` and `mypy` pass.

## Reviews

Revision cycles: 2
Reflection rows written: 2

The first review found that the term cap turned a quoted flag such as `-rf` into an exclusion, and that no test proved the wait loop of the watcher. The second pass found that a question of stop words and one quoted flag lost its match. The third pass approved the code. A fourth pass approved the merge with the organization rule. Its note led to a PostgreSQL test with two owners who share and one stranger.

## Known limits

- PostgreSQL makes no term from a few signs such as `½`. If such a sign is the only word that the term cap keeps, the lexical search can match nothing.
- A subagent can copy the saved blocks of its parent before the recall runs. A stop keeps that copy.
