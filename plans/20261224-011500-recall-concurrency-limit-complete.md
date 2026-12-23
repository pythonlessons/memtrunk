# Completion report: a limit for recalls that run at the same time

**Plan:** `20261223-225000-recall-concurrency-limit-plan.md`
**Branch:** feat/recall-concurrency-limit
**Risk:** HIGH
Test gate: targeted, full suite left to the CI of the pull request

## Result

- `memoryRecallMaxConcurrent` (default 0, no limit) sets how many recalls search at the same time in one process. Two worker processes allow twice the number.
- `memoryRecallMaxWaitMs` (default 0, no limit) ends a recall that waits longer for a place.
- With the defaults, no recall takes a place, and each entry point sends the same statements as before. The timing line has two new fields, `place_wait_ms` and `busy`.
- No large file grew.

## Decisions

- A recall holds a place only while it searches. A saved block that is sent again needs no place.
- A free place goes to the waiting person with the fewest running recalls, then to the person who waited longest. The wait of a person starts again when one of their recalls ends, so the waiting persons take turns.
- A recall with no place in time ends like a recall that reaches the maximum time. It returns no memories, and it writes no block, no injection event and no recall count. The next request searches again.
- The reason is in the log warning and in `busy=1` of the timing line. The reply of `POST /v1/recall` sets `shed`. The MCP tool gives the same text as for an empty result, as it does at the maximum time.
- `NoRecallPlace` is a `BaseException`, so no fail-open handler reads it as a search that found nothing.

## Numbers

PostgreSQL 16 with 320,000 synthetic rows. One VM with 2 CPUs ran the database and the load, on a busy host. Each run had a maximum time of 6 s on both sides, and the two sides ran in turns for 60 s each. The load tool sends the next recall as soon as one ends. "Useful" means that the recall returned memories.

| Recalls at once | Places and wait limit | Useful recalls per second, without / with the limit | Median time of a useful recall, with the limit |
|---|---|---|---|
| 50 | none on both sides | 0.21 / 0.21 | 5.3 s |
| 50 | 2 places, 2 s | 0.00 / 2.31 | 2.5 s |
| 50 | 3 places, 2 s | 0.00 / 1.94 | 2.9 s |
| 50 | 4 places, 2 s | 0.00 / 0.37 | 4.6 s |
| 50 | 6 places, 2 s | 0.00 / 0.00 | none |
| 50 | 3 places, no wait limit | 0.00 / 0.12 | 4.9 s |
| 10 | 3 places, 2 s | 1.14 / 2.75 | 2.3 s |
| 1 | 3 places, 2 s | 1.94 / 2.87 | 0.34 s |

- With 1 recall at once, no recall ever waits. The difference in that row is the noise of the host.
- Most recalls still get no memories at 50 at once: with 2 places, 1,329 of 1,485 returned none, most of them after the wait of 2 s. The limit makes some recalls useful. It adds no capacity.
- **One heavy person:** 40 of the 50 loops belonged to one person, with 3 places and a wait of 2 s. That person got 36 useful recalls, and the three others got 29, 31 and 28. Without the limit, 2 recalls were useful in total.
- **Values for a server with 2 CPUs:** `memoryRecallMaxConcurrent` 2, `memoryRecallMaxWaitMs` 2000 and `memoryRecallMaxMs` 6000. Set all three. Without the wait limit, a recall can wait so long that too little time is left for its search.

## Evidence

- 25 files for recall, limits, sharing, isolation, erase, settings and docs on SQLite: 4112 passed, 21 skipped, exit 0. `test_recall_places.py` holds 45 of these tests.
- On PostgreSQL 16: `test_project_share_pg.py` 3 passed and `test_advisory_lock_pg.py` 10 passed, both exit 0. In `test_nearest_semantic_facts_pg.py`, 40 of 41 tests passed. The setup of the other one reached the time limit of 120 s on the overloaded test host. The CI runs this file.
- A random test ran 400 seeds in two modes with cancels, errors, wait limits and changes of the limit. No place was lost or given twice.
- Each rule of the plan has a test that fails without the rule.
- `ruff` and `mypy` pass.

## Reviews

Revision cycles: 1
Reflection rows written: 1

The first review found that the queue of one person held back everybody else when there was one place. The persons now take turns, and a test with one place proves it. The review also found that a change of the limit to 0 did not free the waiting recalls at the next start. The verdict on the final commit is in the pull request.

## Known limits

- One person can use all places while nobody else waits. A running recall is never stopped for another person.
- The limit counts one process. It does not know the recalls of another worker.
- The load tool called `recall()` directly. The numbers hold no HTTP time and no reranker.
