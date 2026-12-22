# Completion report: keep the recall scope on every loop search

**Plan:** `20261222-140000-recall-scope-self-exclusion-plan.md`
**Branch:** fix/recall-scope-self-exclusion
**Test gate:** targeted. The full suite and the PostgreSQL tests are left to the CI of the pull request.

## Result

All three defects are real, and all three are fixed.

- The loop context of a note-only request now carries the resolved scope, the session exclusion and the subagent row rules.
- Recall and its hops exclude the requesting session by `attribution_session_id`. The ledger key still uses `session_id`.
- `classify_client_utility` returns `side_request` for the progress-label helper of Claude Code.

One function in `injection/loop_context.py` now builds every loop context, and it takes no default for a scope field.

## Evidence

- On a clean copy of `78762140`, 17 defect tests fail and the control tests pass.
- On the final tree, the 33 related test files and the new scope tests give 4011 passed and 17 skipped, exit 0.
- `ruff` and `mypy` pass.
- 16 mutants each remove or break one guard. Each one makes a test fail.
- A separate review approved the change.

## Known limits

- `HopServiceRequest.cross_project` still defaults to `true`. A caller must send back each field of the loop context that it received.
- Eager recall is empty for a client whose only rows are its own rows of the last 30 minutes.
