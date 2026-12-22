# Plan: keep undigested turns and scrub derived rows

**Branch:** fix/digest-turn-loss
**Risk:** HIGH (data loss)
**Test gate:** targeted. CI runs the full suite.

## Objective

Fix three write-side defects:

1. A digest of a large session skips a failed chunk but stamps its turns as consolidated. No later run reads them.
2. When the LLM summarizers of a user fail, the extractive summarizer serves the digest and consumes the turns.
   The digest holds no facts, and no later run repeats it with the LLM.
3. The secret scrub covers the digest text but not the facts, the decisions, the procedures and the session roll-up.

## Phases

1. Move code out of `ingestion/consolidation.py`, so that the file does not grow. No behavior change.
2. Fix the three defects, with a failing test first for each one.

## Files

- `memory/memtrunk_memory/ingestion/consolidation.py`, `memory/memtrunk_memory/ingestion/digest_coverage.py` (new)
- `memory/memtrunk_memory/ingestion/summarizer.py`, `memory/memtrunk_memory/ingestion/summarizer_resolution.py`
- `memory/memtrunk_memory/ingestion/ingest_plan.py`, `memory/memtrunk_memory/ingestion/item_progress.py` (new)
- `memory/memtrunk_memory/repositories/session_memory.py`, `memory/memtrunk_memory/repositories/session_scan.py` (new)
- `memory/memtrunk_memory/hooks_cli.py`
- tests in `memory/tests/`, `memory/README.md`, `CHANGELOG.md`

## Acceptance criteria

- The turns of a failed chunk stay in the working tier with no stamp, and the next run digests them.
- The digest row names only the turns that it covers.
- A session whose chunk always fails stops after the usual failure count and does not loop.
- A user whose LLM chain fails (stored candidates or a serving fallback) keeps the turns for a later run. A user with no LLM summarizer still gets extractive digests.
- A session whose job is not done takes no place in the bounded enqueue scans, so it cannot keep newer sessions out.
- The erase check still covers every turn that the run loaded.
- Each stored fact, decision, procedure and roll-up gets the same scrub as the digest text. A new claim gets that scrub before the adjudicator prompt.
- Each defect test fails on `78762140`. Control tests pass on both sides.
