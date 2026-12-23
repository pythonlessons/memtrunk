# Plan: a limit for recalls that run at the same time

**Branch:** feat/recall-concurrency-limit
**Risk:** HIGH (the recall path of every request)
**Test gate:** targeted. CI runs the full suite.

## Objective

A small server slows down when many recalls run at once. With a maximum time, all of them can then reach that time, and none returns a result. An operator can now limit how many recalls search at the same time. The others wait for a place.

## Settings

Both defaults set no limit. Each key also has an environment variable.

| Key | Default | Effect when it changes |
|---|---|---|
| `memoryRecallMaxConcurrent` | `0` (no limit, at most 1000) | At most this many recalls search at the same time in one process |
| `memoryRecallMaxWaitMs` | `0` (no limit, at most 60000) | The longest time that a recall waits for a place. It acts only with a limit of recalls |

The limit counts the recalls of one process. Two worker processes allow twice the number.

## Rules

- A recall holds a place only while it searches. A saved block that is sent again needs no place.
- The wait counts against the maximum time of the recall and against the deadline of the caller.
- A recall that gets no place in time ends like a recall that reaches the maximum time. It returns no memories. It writes no block, no injection event and no recall count. The log names the reason.
- A free place goes to the waiting person with the fewest running recalls. Between equal persons, the one who waited longest goes first. The wait of a person starts again when one of their recalls ends.
- A recall gives its place back when it ends, fails or is cancelled. A cancel during the wait leaves no place taken.
- A recall holds no database connection while it waits.
- A smaller limit stops no running recall. A larger limit acts at the next start or end of a recall.

## Files

- `memory/memtrunk_memory/shared/recall_places.py` (new), `shared/recall_limits.py`, `shared/recall_timing.py`
- `memory/memtrunk_memory/retrieval/recall.py`
- the settings modules of the recall limits, `memory/.env.example`, `docs/how-it-works.md`, `docs/troubleshooting.md`, `CHANGELOG.md`, tests

## Acceptance criteria

- With the defaults, a recall takes no place, starts no timer and sends the same statements.
- With a limit of N, never more than N recalls search at once, also with pooled owners and nested tasks.
- One person with many waiting recalls does not hold back another person: the next free place goes to the other person.
- After a cancel at any point of the wait or the search, all places are free again.
- For each entry point, a recall with no place in time returns the empty result of that entry point and writes nothing. The next request searches again.
- No large file grows.
