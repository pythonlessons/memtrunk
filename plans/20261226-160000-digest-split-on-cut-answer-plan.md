# Plan: split a digest chunk when the model answer is cut

**Issue:** https://github.com/pythonlessons/memtrunk/issues/262
**Branch:** fix/digest-split-on-cut-answer
**Autonomy:** L3

## Problem

A digest answer that reaches its output limit is cut. The summarizer then sends the same prompt again with twice the limit, up to 16,384 tokens. The time limit of a request is fixed at 60 seconds. A model that writes slowly cannot finish the second answer in that time. The job fails, and a later run sends the same two requests again.

## Decision

When a digest answer is cut, the summarizer splits the chunk in two halves and digests each half. No digest request asks for a larger output than the first one, so no request needs more time than today. The time limit stays.

- **Order.** The halves of one chunk run one after the other. The second half gets the facts of the first half as known facts, so that it does not state them again.
- **Facts that cross the cut.** The second half also gets the end of the first half as context, up to a fixed number of characters. The prompt marks it as context.
- **One digest.** The parts merge with the present merge step. The session still stores one digest.
- **One long message.** A chunk of one turn splits the text of that turn, at a line or word boundary. Each part keeps the time and the role of the turn.
- **End of the splitting.** A part below a minimum size, or a chunk that used its request limit, does not split again. Then the complete XML blocks of the cut answer count, when they hold a valid summary. If they do not, the part fails as today.
- **Request limit.** One chunk sends at most a fixed number of requests to one model. The number includes the stricter retry of the quality gate.
- **Progress.** Each finished request reports progress, so a chunk with several requests does not look stalled.
- **The setting `digestTruncationRetryEnabled`.** When it is off, a cut answer leads to no further request. The complete blocks count as above.
- **Other calls.** Synthesis and adjudication keep the present retry with a larger limit.

## Phase 1: the split, its limits and tests

Risk: MEDIUM

- **Files-touched:** `memory/memtrunk_memory/ingestion/summarizer.py` (1,922 lines, must not grow), a new module beside it for the split, `digest_coverage.py` if a part fails, new test files, `CHANGELOG.md`, and the README and docs lines that describe the retry
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Acceptance criteria:**
  - A test with a model that writes slowly shows that a cut answer leads to a stored digest. It fails with the old code.
  - A chunk that was cut once does not send the same two requests again in each later run.
  - A single very long message ends in a stored digest or in the final failed state of the job. A test counts all requests until then.
  - A fact that needs text from both sides of the cut reaches the model in one request.
  - The session has one stored digest, and each turn is a source of it one time.
  - A test counts the requests of one chunk in the worst case and compares them with the limit.
  - No single request can run longer than the stall limit of the digest worker, also with the lowest stored value of that limit.
  - The daily spend cap counts each request.
  - With an answer that is not cut, the requests and the stored rows are the same as before.

## Phase 2: review

Risk: MEDIUM. One independent review of the whole change.

## Phase 3: repairs after the review

Risk: HIGH. The change touches the daily spend cap and the check that guards stored facts.

- **Files-touched:** `memory/memtrunk_memory/ingestion/digest_split.py`, `digest_cap.py`, `tagged_claims.py`, the job handling beside them when the repair needs it, `memory/tests/` digest test files, `CHANGELOG.md`, `memory/README.md`
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Acceptance criteria:**
  - When the cap refuses a further request, the job stays pending until the next UTC day, also when a part is stored. A second run on the same day takes no unread turn without a model.
  - The claim check takes linear time on each input shape. A test fails on the quadratic form.
  - A database error in the reservation reaches the normal fault path of the job. It sets no wait until the next day and no request goes out.
  - The module docstrings state the real cost rule of a served request and that the first request to a second model has no reservation.
  - At the cap, the stricter retry of an answer that is not cut is refused. The PR text says so.
