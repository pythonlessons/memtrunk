# Completion report: user purge and the reuse of a deleted memory id

**Plan:** `20261225-023000-user-purge-and-id-reuse-plan.md`
**Branch:** fix/user-purge-and-id-reuse
**Issues:** #115, #95, #70

Test gate: targeted (the files below), full suite left to the CI of the pull request. The pull request holds the verdict of the review.

## Result

1. **Add-on rows (#115).** A hook checks its sources in three tables: the captured turns, the memories and the injection events. The transaction that deletes the last rows of one of them first calls `erase_user` of the erasure provider, under the erase lock. One purge makes three calls, so the method must be safe to repeat.
2. **Child rows (#95).** Each batch of memories deletes its chunks, concepts and entity mentions in its own transaction.
3. **Ids (#70).** `session_memory` uses AUTOINCREMENT on SQLite. The table of an existing file is rebuilt in one transaction. The sequence starts above the highest id that is in use or that a stored reference names.

## How an existing SQLite file gets the fix

- Up to 4 MB, the next hook, `memtrunk mcp` or warm service start rebuilds the table.
- Above 4 MB, a start logs one warning. The user runs `memtrunk db upgrade` one time.
- The HTTP service does not change the file at its start. It needs `memtrunk-memory db upgrade`.
- The rebuild needs free disk space of about three times the size of the file.

## Proof on the old code

- #115 and #95: 12 of 13 new tests failed. The six hook cases left the add-on row, for all three source tables. The stop test found child rows with no memory.
- #70: without the table argument and the rebuild, a deleted id was used again.

## Measured rebuild times

The test machine was busy, and the times change with the load.

| Rows | Vectors | File | Time |
|---|---|---|---|
| 1,000 | float32 | 5.4 MB | 0.12 to 0.45 s |
| 1,500 | float32 | 7.7 MB | 0.28 to 0.65 s |
| 10,000 | float32 | 47 MB | 2.2 to 5.5 s |
| 10,000 | JSON text | 93 MB | 5.0 to 11.3 s |

The review measured 3.0 to 3.7 s for a file of 8 MB on a busier machine. So the bound for a start is 4 MB. Nobody measured 50,000 rows.

## Tests

- `tests/test_sqlite_id_rebuild.py` and `tests/test_user_purge_sources.py`: 77 passed, exit 0.
- `tests/test_restated_facts.py`, `tests/test_reused_target_ids.py` and `tests/test_erase_of_a_shown_fact.py`: 132 passed, exit 0.
- `tests/test_extension_registration_and_erasure.py`, `tests/test_ledger_erase_forms.py`, `tests/test_principal_and_purge_erasure.py`, `tests/test_subagent_turn_facts.py` and `tests/test_erase_during_model_call.py`: 290 passed, exit 0.
- `tests/test_subagent_turn_facts_purge_pg.py` on PostgreSQL: 7 passed, exit 0.
- `tests/test_memory_retention_pg.py -k "purge or erase"` on PostgreSQL: 34 passed, 23 deselected, exit 0.
- `ruff check`: exit 0. `mypy` and the full suite: left to CI.
- Each guard has a test that fails without it. The open reader test has no mutant.

## Review

- The first review asked for a revision. It attacked the rebuild with a file of release 0.8.0, a kill at 10 points in the work, five processes at once, a full disk and a read-only file. No attack lost data.
- It found a count of 0 in the report of a purge, a wrong statement about disk space, two missing test cases and five small points. All are fixed. Five comments about old ids follow in the pull request for the entity issues.

Revision cycles: 1

## Limits

- A purge does not stop capture. A turn, a memory or an event that arrives after its table was drained stays until the next purge. The count after the purge shows it.
- An id that SQLite used two times before the rebuild stays as it is. So the parent rule of the session erase stays strict.
- The rebuild reads memory ids from the tables of the core only, not from tables of an add-on.
- When `erase_user` deletes rows of another core table than the tool excerpts, the count of that table can be too low.
