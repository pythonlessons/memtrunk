# Plan: keep the recall scope on every loop search

**Branch:** fix/recall-scope-self-exclusion
**Risk:** HIGH (recall isolation)
**Test gate:** targeted. CI runs the full suite.

## Objective

Fix three recall defects:

1. A request whose only memory is the mechanism note gets a loop context without the resolved scope.
   A later search then runs with `cross_project=True`, and a request with no project reads every project of the user.
2. Recall excludes the requesting session by `session_id` only. A client that sends its session id only as
   `attribution_session_id` gets its own turns back.
3. The Claude Code progress-label helper is not classified as a side request. Its fixed text is in the `system` prompt,
   and the classifier reads only the last user message.

## Phases

1. Move the utility literal tables to `shared/request_literals.py` and build every loop context in `injection/loop_context.py`. No behavior change.
2. Fix the three defects, with a failing test first for each one.

## Files

- `memory/memtrunk_memory/injection/recall_injection.py`, `memory/memtrunk_memory/injection/loop_context.py` (new)
- `memory/memtrunk_memory/shared/content_filters.py`, `memory/memtrunk_memory/shared/request_literals.py` (new)
- tests in `memory/tests/`, `CHANGELOG.md`

## Acceptance criteria

- A hop from a note-only request with no project reads only the rows that have no project.
- A hop from a note-only request keeps the session exclusion and the subagent row rules of the request.
- Recall excludes the session id that capture stores, also when `session_id` is absent.
- The ledger key does not change.
- The progress-label request is a side request. A user who quotes the text in a message is not.
- Each defect test fails on `78762140`. Control tests pass on both sides.
