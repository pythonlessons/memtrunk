**Issue:** https://github.com/pythonlessons/memtrunk/issues/60

## Plan: Discard derived rows when an erase commits during a model call

A worker reads source rows, calls a model and then writes derived rows. An erase can commit between the read and the write. The worker then stores erased text again. One guard module makes each such write check its source rows under a lock that every erase also takes.

**Worktree:** `.claude/worktrees/erase-write-race`
**Branch:** fix/erase-write-race
**Autonomy:** L3 (approved by the owner on 2026-12-22, HIGH risk merge included)
**Test gate:** targeted
**Changelog:** file

### Design

New module `memory/memtrunk_memory/repositories/erase_guard.py`.

- **Erase side.** `lock_for_erase(session, user_id)` is the first statement of each erase transaction. On PostgreSQL it takes an exclusive transaction advisory lock for the user. It waits for the writers that already passed their check. The next statement of the erase then sees their rows. On SQLite it takes the write lock with `BEGIN IMMEDIATE`.
- **Writer side.** A writer calls the guard in its write transaction, after its last slow call. On PostgreSQL the guard tries to take the same lock in shared mode and never waits. A failed try means that an erase of this user runs, so the writer discards its rows. A guard that waited could deadlock with an erase, because the writer can already hold row locks. On SQLite the guard first makes sure that the transaction holds the write lock.
- **Check.** With the lock held, the guard reads the source rows again. A source row survives only when its id exists for the user and each identity column that the worker read still has the same value. The identity columns are `ts`, `role`, `content`, `project`, `sessionId` and `sessionContentId`. So a reused SQLite id (issue 70) with other content does not count.
- **Capture turns.** Enrichment checks its capture turns by id. SQLite never reuses an id of that table (`AUTOINCREMENT`).
- **Fail closed.** One missing source discards the whole derived transaction. Enrichment discards only the turns that are gone, because each memory row has one source.
- **User purge.** The purge commits in batches. It now deletes sources before the rows that derive from them: capture turns, then memories, then the child tables. A writer that commits before the lock of a later batch is still in reach of that batch. A writer after it finds no source.
- **No migration.** The lock is a PostgreSQL advisory lock. No table and no column changes.

An erase marker table was the other option. It needs a migration and a retention rule, and it gives no extra safety.

### Write paths after a slow call

| Path | Source rows | Guard |
|---|---|---|
| `enrichment.enrich_batch`, memories and concepts | capture turns | keep only turns that still exist |
| `enrichment.enrich_batch`, entity mentions (second transaction) | the new memories | skip memories that are gone |
| `enrichment._write_reembed_results` | the memory row | the UPDATE matches id and content |
| `enrichment._backfill_chunks` | the memory row | discard the chunks |
| `consolidation._digest_and_store` (digest, facts, procedures, roll-up, relations, entities) | all turns, and the prior digests of a roll-up | discard the attempt, charge the spend, release the job |
| `consolidation.consolidate_episodic_to_semantic` and `consolidate_to_procedural` | the digests of the group | discard the group |
| `repositories/agent_report.persist` | the turns | existing recheck, plus the lock for PostgreSQL |
| `agent_report_facts._store` | the report row | discard |
| `subagent_turn_facts._write` | the report row | discard |
| `dedup_sweep` merge, stamp and labels | the cluster rows | skip the cluster |

Not in scope, because no stored row is the source: direct ingest, document sync and the recall event of a live request. The archive sweep makes no model call. It runs in one transaction with the delete of the source.

**Phases: 1**

1. **Phase 1: guard every derived write**
    - **Objective:** After an erase that commits during a model call, no row with erased text remains when the worker finishes.
    - **Risk:** HIGH. Privacy erase and concurrency on PostgreSQL.
    - **Files-touched:**
      - `memory/memtrunk_memory/repositories/erase_guard.py` (new)
      - `memory/memtrunk_memory/repositories/session_erasure.py` (487 lines)
      - `memory/memtrunk_memory/repositories/purge.py` (314 lines)
      - `memory/memtrunk_memory/repositories/agent_report.py` (479 lines)
      - `memory/memtrunk_memory/repositories/session_memory.py` (3874 lines, a few lines only)
      - `memory/memtrunk_memory/admin/projects.py` (235 lines)
      - `memory/memtrunk_memory/ingestion/enrichment.py` (1620 lines, a few lines only)
      - `memory/memtrunk_memory/ingestion/consolidation.py` (3069 lines, a few lines only)
      - `memory/memtrunk_memory/ingestion/agent_report_facts.py` (242 lines)
      - `memory/memtrunk_memory/ingestion/subagent_turn_facts.py` (590 lines)
      - `memory/memtrunk_memory/ingestion/dedup_sweep.py` (898 lines, a few lines only)
      - `memory/tests/erase_race_support.py` (new)
      - `memory/tests/test_erase_during_model_call.py` (new, SQLite)
      - `memory/tests/test_memory_retention_pg.py` (436 lines, PostgreSQL cases, because CI runs this file)
      - `CHANGELOG.md`
    - **Parallel-safe:** no (single phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - Enrichment and digest, each with a session erase, a project erase and a user purge inside the model call: no row with erased text remains, on SQLite and on PostgreSQL.
      - The worker checks its sources in the write transaction. It writes no entity and no relation when a source is gone.
      - On PostgreSQL, an erase that starts after the check waits for the writer and then removes its rows. A writer that reaches its check during an erase discards its rows.
      - A source id that an unrelated new row reuses on SQLite does not count as the source.
      - A digest without an erase stores the same rows as before.
      - A discarded digest charges its spend and releases the job.
      - Each guard has a test that fails when the guard is removed.
      - CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_erase_during_model_call.py` in `memory/`. EXPECT: exit 0.
      - CHECK: `python -m pytest -p no:cacheprovider -q tests/test_memory_retention_pg.py` in `memory/` with `MEMTRUNK_TEST_PG_DIRECT_URL` set. EXPECT: exit 0 and no skip.
      - CHECK: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` in `memory/`. EXPECT: exit 0.
      - CHECK: `python -m mypy memtrunk_memory ../memtrunk_launcher` in `memory/`. EXPECT: exit 0.
    - **Steps:**
        1. Write the race tests first and record that they fail on `develop`.
        2. Add the guard module and lock each erase.
        3. Guard each writer in the table.
        4. Reorder the purge.
        5. Add the changelog entry. Run the tests and the lint gates.

**Risks/Followups**
- A digest that starts to commit while another erase of the same user runs is discarded and costs one more model call.
- An erase waits for a writer that passed its check. A wait over the statement timeout (5 s by default) fails the erase with no change. A retry is safe.
- A claim that folds into a fact of another session, which is erased during the adjudicator call, is lost. No erased text returns.
- The digest prompt can hold known facts of other sessions. The lineage does not record them, so no erase finds a digest that repeats one, with or without a race.

**Changes against the plan**
- `memory/memtrunk_memory/repositories/graph.py` got one docstring line about the lock order.
- Existing tests that drive a writer with source rows that do not exist now stub the source check or store real rows. `test_session_memory_reader_census.py` lists the new reader.

**Phase 1 outcome**
- The race tests failed on the unchanged code: 98 of 119 cases. The other 21 are controls or cases that an existing check covers.
- Final code: 3333 passed and 17 skipped in the targeted SQLite set, 53 passed in the two changed PostgreSQL files. `ruff check` and `mypy` passed.
- 29 mutants ran. Each one failed at least one test.
