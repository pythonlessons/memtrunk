# Plan: limits for the work of one recall

**Branch:** feat/recall-limits
**Risk:** HIGH (cancel paths of the hot path)
**Test gate:** targeted. CI runs the full suite.

## Objective

An operator can bound the work of one recall on a small server. Today a caller that sends no deadline gets a recall with no time limit, and the service finishes a recall when the caller has already gone. On PostgreSQL, a query with one common word ranks every matching row.

## Settings

Each key also has an environment variable. A stored value wins over the environment. Every default keeps the current behavior.

| Key | Default | Effect when it changes |
|---|---|---|
| `memoryRecallMaxMs` | `0` (no limit, at most 60000) | A recall, a hop, `memory_recall` and the admin recall stop at this time. A shorter deadline of the caller still wins |
| `memoryRecallStopOnDisconnect` | `false` | The service cancels a recall or a hop when the client closes the connection |
| `memoryLexicalMaxTerms` | `0` (no cap, at most 200) | PostgreSQL searches for the first distinct words of the query only, without stop words |
| `memoryLexicalMaxRows` | `0` (no cap, at most 100000) | PostgreSQL ranks the newest matching rows only |

## Rules

- A recall that stops at a limit behaves like a recall that misses the deadline of its caller. The request goes on with no block, and no write starts.
- The filters for owner, project, tier, role, age and hidden rows run before the row cap. The cap can only remove rows.
- A recall that a disconnect stops writes no ledger entry and no injection event.
- SQLite keeps its own search. The two lexical caps apply to PostgreSQL.

## Phases

1. **Make room.** Move the recall routes out of `app.py` and the PostgreSQL lexical statement out of `session_memory.py`. No behavior change. Risk: LOW.
2. **Time limit and disconnect.** Risk: HIGH.
3. **Lexical caps.** Risk: MEDIUM.
4. **Docs and changelog.** Risk: LOW.

## Files

- `memory/memtrunk_memory/app.py`, `routes_recall.py` (new), `openapi.json` if the routes change it
- `memory/memtrunk_memory/shared/`: `recall_limits.py` (new) with its settings, knob and default modules, `knob_registry.py`, `knob_defaults.py`, `settings.py`
- `memory/memtrunk_memory/repositories/lexical_query.py` (new), `repositories/session_memory.py`
- `memory/memtrunk_memory/injection/recall_injection.py`, `injection/loop_reading.py`, `admin/reads.py`, `admin/settings_view.py`
- `memory/.env.example`, `docs/`, `CHANGELOG.md`, tests

## Acceptance criteria

- With default settings, the statements and the replies are the same as before.
- A recall with no deadline from the caller stops at `memoryRecallMaxMs`.
- After a disconnect, the recall task ends, its database statement stops, and the ledger is unchanged.
- The capped lexical statement keeps each filter, and EXPLAIN shows that it ranks at most the cap.
- `app.py`, `session_memory.py`, `recall_injection.py`, `recall.py` and `knob_registry.py` do not grow.
