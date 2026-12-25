# Completion report: consent and retention of waiting turns

**Plan:** `20261225-014500-consent-and-retention-plan.md`
**Branch:** fix/consent-and-retention
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/188

Test gate: targeted (the files below), full suite left to the CI of the pull request.

## Result

1. **Issue 151.** An erase of a project also deletes the waiting turns with no project that belong to it. So no digest of an earlier project reads them. This holds for a project delete and for a session removal.
2. **Issue 152.** One retention sweep expires the old turns of each closed project of a session.
3. **Issue 154.** Enrichment makes no memory row for a turn that the retention sweep would delete again. While consolidation is on, an old turn that waits for its first digest still gets its row.
4. **Issue 155.** A failed read or delete for one user leaves the other users running. The sweep raises the first error at its end, so the health counter of the tick sees it.

The parked sweep now also makes one delete call for each transaction. Before, a transaction could delete turns after it took the graph lock. A writer that holds a lock on one of these turns and waits for the graph lock then ends in a deadlock.

No migration and no new setting.

## Which turns an erase takes

- The history of a session decides the project of a turn: the stored rows, the archive rows and the captured turns with no memory row.
- An erase of project B takes a waiting turn with no project only when the history puts it in B. This covers turns of a subagent, texts of a client program and archived turns.
- When only the stored rows put a turn in B, the turn stays. It gets the project that the history names, so no digest moves it.
- A turn that a digest read stays in the group with no project. No digest reads it again.
- An erase names one project key. The turns of a linked key stay.
- The erase result, the project counts and the session list include these turns. The counts before the erase leave out the archive. The session list leaves out a session that has no stored turn of the project.

## Evidence

| Files | Result |
|---|---|
| `test_erase_of_waiting_turns.py`, `test_parked_expiry_projects.py`, `test_parked_expiry.py`, `test_parked_expiry_failures.py`, `test_session_memory_reader_census.py` | 233 passed, exit 0 |
| `test_enrichment_retention_skip.py` with the reader census, on an earlier commit | 159 passed, exit 0 |
| `test_erase_of_loose_turns.py` with the waiting turns, on an earlier commit | 43 passed, exit 0 |
| `test_memory_archive_pg.py`, `test_hidden_row_counts_pg.py`, `test_parked_expiry_pg.py` on PostgreSQL | 62 passed, exit 0 |
| `test_memory_archive_pg.py` with the deadlock test | 44 passed, exit 0 |

- Each finding has a test that failed before the fix, or a red control after it. The reviewer ran the red control of issue 154: 13 tests fail without the rule.
- Each important guard has a mutant that makes a test fail.
- The reviewer compared 240 random erases with a model in plain code. It found no turn of another project deleted and no unread text of the erased project left.
- `ruff check` and `mypy` pass.

Left to CI: the full SQLite suite and the other PostgreSQL files.

## Review

An independent reviewer read the change four times. The first two verdicts were NEEDS_REVISION, with five and with two major findings. The last verdict is APPROVED.

Revision cycles: 2

Reflection rows written: 2

## Known limits

- A digest run places a turn with no project by the stored rows only. A captured turn with no memory row does not count there. Issue 213 covers it.
- A turn with no project that arrives after the erase goes to the project before it.
- A late turn gets no row when it is older than the retention window and older than a digest of its session and project.
- A text of a client program behind an injected block or a no-break space can get its row again after each sweep.
- On a very large store the count of these turns stops after about 2 seconds, and the page shows the stored counts.
- In one run under load, the search for these turns alone took 27 seconds for a session of 200,000 rows. Each statement stayed below 3 seconds.
- The parked sweep takes two of its 100 batches for each project and user, before one. So one sweep reaches about half as many users with parked turns, and the next sweep continues.
- When the first read for all users fails and each read for one user works, the sweep only logs it.
- A gate that cannot be read ends the parked expiry of that user for the sweep.
- A test on PostgreSQL covers the deadlock with a writer that holds a row lock. Nobody tested a killed process or a capture that runs during an erase.
