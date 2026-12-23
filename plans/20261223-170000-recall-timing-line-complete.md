# Completion report: one timing line for each recall

**Plan:** `20261223-143000-recall-timing-line-plan.md`
**Branch:** feat/recall-timing-line
**Risk:** MEDIUM. The owner merges the pull request.
Test gate: targeted, full suite left to the CI of the pull request

## Result

- Each recall writes one INFO line with numbers and a fixed entry label. It covers the recall block, a hop, `memory_recall`, the admin recall and a direct call of `recall()`.
- The line also appears when a recall fails, reaches its deadline or is cancelled.
- The line holds the wait for a pooled connection and the wait for a recall thread. No number for these waits existed before.
- A request that replays a saved block, or that a setting or a consent stops, writes no line.
- `recall.py` keeps its size, and `recall_injection.py` has 82 fewer lines.

## Decisions

- The change has no setting. It adds a log line and changes no reply, stored row or metric name.
- The flag fields are named `fail`, `deadline`, `cancel`, `dense_skip` and `rerank_fail`. A log search for "failed" or "skipped" does not find a healthy recall.
- Each `recall()` has its own collector. Two calls in one request record two splits in the metrics, and the line shows their sum.
- Info lines use at most half of the size limit of the warm service log, so warnings keep their room.

## Evidence

- Each entry point has a test for one line on success, on failure and on a cancel. A privacy test puts marker text into every input and finds none of it in the line.
- 29 mutants of the implementation and 19 mutants of the independent review ran. The rules for one line, for its flags and for its content each have a test that fails without the rule. The guards that keep an error of the timing code out of a recall have a test for the stage timer and for the log call only.
- On PostgreSQL 16 with 320,000 synthetic rows, one load test compared both versions on a busy host. At 1 concurrent recall the median was 235 ms without the change and 230 ms with it. At 10 concurrent recalls it was 3,400 ms and 4,383 ms, and p95 was 8,386 ms and 7,913 ms. Nobody measured the noise of the host with two equal versions, so the test shows no clear effect and cannot exclude a small one. The line showed a pool wait of 1.5 s for each recall at 10 concurrent recalls with the default pool. That is a sum over the parallel parts of a recall.
- `ruff` and `mypy` pass.

## Reviews

Revision cycles: 2
Reflection rows written: 2

The first review found that the line could fill the size limit of the warm service log, that one test depended on the speed of the host, and that the docs left out the check of a connection. The second review found edge cases of the log limit and wrong sentences in this report. All are fixed.

## Known limits

- The scope time and the selection time are set for the recall block only.
- SQLite reports 0 for both pool fields.
- The warm service writes no more timing lines when all its log lines together reach half of the log limit. Without other lines, that is a few hundred recalls.
