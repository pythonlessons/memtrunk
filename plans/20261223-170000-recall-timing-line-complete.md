# Completion report: one timing line for each recall

**Plan:** `20261223-143000-recall-timing-line-plan.md`
**Branch:** feat/recall-timing-line
**Risk:** MEDIUM. The owner merges the pull request.
Test gate: targeted, full suite left to the CI of the pull request

## Result

- Each recall writes one INFO line with numbers and a fixed entry label. It covers the recall block, a hop, `memory_recall`, the admin recall and a direct call of `recall()`.
- The line also appears when a recall fails, reaches its deadline or is cancelled.
- The line holds the wait for a pooled connection and the wait for a recall thread. No number for these waits existed before.
- A request that replays a saved block, or that a gate closes, writes no line.
- `recall.py` keeps its size, and `recall_injection.py` has 82 fewer lines.

## Decisions

- The change has no setting. It adds a log line and changes no reply, stored row or metric name.
- The flag fields are named `fail`, `cancel`, `dense_skip` and `rerank_fail`. A log search for "failed" or "skipped" does not find a healthy recall.
- Each `recall()` has its own collector. Two calls in one request record two splits in the metrics, and the line shows their sum.
- Info lines use at most half of the size limit of the warm service log, so warnings keep their room.

## Evidence

- Each entry point has a test for one line on success, on failure and on a cancel. A privacy test puts marker text into every input and finds none of it in the line.
- 29 mutants of the implementation and 19 mutants of the independent review ran. Each guard of the line has a failing test when it is removed.
- On PostgreSQL 16 with 320,000 synthetic rows, the time of a recall with and without the change shows no difference above the noise of the host. The line showed a pool wait of 1.5 s for each recall at 10 concurrent recalls with the default pool.
- `ruff` and `mypy` pass.

## Reviews

Revision cycles: 1
Reflection rows written: 1

The review found two problems. The line could fill the size limit of the warm service log, and one test depended on the speed of the host. Both are fixed.

## Known limits

- The scope time and the selection time are set for the recall block only.
- SQLite reports 0 for both pool fields.
