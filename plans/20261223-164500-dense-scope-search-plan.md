# Plan: a cheaper vector search for narrow scopes, and an index for facts

**Branch:** feat/dense-scope-search
**Risk:** HIGH (search results and a migration)
**Test gate:** targeted. CI runs the full suite and the PostgreSQL tests.

## Objective

The vector index covers the rows of all users. PostgreSQL walks the index and drops the rows of other users and projects after the walk. For a small user or a narrow project, the walk visits many rows, takes long and still misses near rows. The search now picks the cheaper of two plans, and facts get their own index.

## Behavior

- Before the search, a capped count reads two btree indexes. It estimates how many rows the scope holds, and it stops at the cap.
- A scope at or below the cap gets an exact scan of its own rows. The result is then the true nearest rows.
- A larger scope uses the vector index as before.
- The cap is the setting `memoryDenseExactMaxRows` (env `MEMORY_DENSE_EXACT_MAX_ROWS`), default 8000. With 0, each search uses the vector index as before.
- The same choice serves the search of a recall, the nearest facts of the dedup and the known facts of a digest.
- The new index `ix_session_memory_facts_hnsw_half` covers the latest semantic and procedural rows only. The two fact searches use it for a scope above the cap.

## Rules

- The count only picks a plan. Each statement keeps every filter for owner, project, tier, role, age, model and hidden rows. A wrong count can cost time and never shows a row of another scope.
- An error in the count falls back to the vector index.
- The migration builds the index with `CONCURRENTLY`. It drops an invalid leftover of a failed build first, so it is safe to run again.
- SQLite keeps its exact scan.

## Files

- `memory/memtrunk_memory/repositories/dense_query.py` (new), `repositories/session_memory.py`
- `memory/memtrunk_memory/migrations/versions/0025_facts_hnsw_index.py` (new)
- the settings modules of the recall limits, `memory/.env.example`, `docs/`, `CHANGELOG.md`, tests

## Acceptance criteria

- On PostgreSQL, a scope below the cap returns exactly the rows of a full scan, in the same order.
- With the setting at 0, the statements of the recall search are the same as before.
- EXPLAIN with bound parameters shows the new index for a fact search above the cap.
- The count reads indexes only and stops at the cap.
- Alembic has one head. The upgrade runs twice after a failed build. Writes go on during the build.
- `session_memory.py` does not grow.
