# Completion report: entities and relations after a delete

**Plan:** `20261225-034500-entity-cleanup-plan.md`
**Branch:** fix/entity-cleanup
**Issues:** #88, #90, #92, #91, #89

Test gate: targeted (the files below), full suite left to the CI of the pull request. The pull request holds the verdict of the review.

## Result

1. **Relations (#88).** Each path that deletes memory rows ends with one closing step, `graph.close_delete`. It takes the deleted ids out of the relations, deletes a relation with no remaining source, and deletes the entities that nothing names. It looks for a relation without a lock first, because most deletes touch none.
2. **Kept entity (#90).** The first and last seen times come from the memories that still mention the entity. The name and the type stay, and the README states what a name can still show. One read for a small group of entities starts at their mentions and gives the count and both times (`entity_values.py`).
3. **Tests (#92).** They cover retention and then a session erase with graph rows, and the entities across the chunks of the hidden row delete. The code was already right there.
4. **Command (#91).** `memtrunk-memory entities prune` counts the graph rows that no stored memory supports. Only `--delete` removes them.
5. **Lock (#89).** The graph lock covers one user. A wait for the graph lock or for the erase lock of a delete can take 30 seconds, and the statement limit then returns to its old value. The enrichment writes the mentions of at most 10 memories of one user in one transaction, and it tries a failed one again, three attempts in all.

## Changes for the session erase

- The bound is 100,000 memory rows, not 200,000. At 200,000 rows, one statement took up to 4.7 s of the 5 s statement limit.
- At 100,000 rows with 10,000 relations, 5,000 restated rows and 50,000 mentions, the erase took 31.2 s in 306 statements on PostgreSQL 16, and its longest statement took 1.11 s. The load was 48 to 51.
- The add-on is always called before the first graph lock. A test records the order.

## Proof on the old code

- #88: the relation and both entity names stayed after a project delete and after a delete of the rows with no project.
- #90: a kept entity kept the time of the deleted memory.
- #89: a delete of one user timed out behind a writer of another user. A wait longer than the statement limit failed. An enrichment batch next to a project delete failed.

## Measured deletes

The test machine had a load of 43 to 57. The times are for the whole delete.

| Case | `develop` before this change | This change | Longest statement |
|---|---|---|---|
| SQLite, 20,000 rows, delete of 100 rows with 300 entities | 0.43 s | 1.23 s | 0.16 s |
| SQLite, 40,000 rows, same delete | 0.53 s | 0.47 s | 0.06 s |
| PostgreSQL, 20 entities of 110,000 mentions, retention of 500 rows | 1.46 s | 2.02 s | 0.28 s |
| PostgreSQL, 80,000 rows and 5,000 entities, retention of 500 rows | 2.70 s | 5.05 s | 1.45 s |
| PostgreSQL, same store, project delete of 19,875 rows | 5.77 s | 8.72 s | 0.68 s |

A bulk load with no `VACUUM` is the worst case. One count of the 20 large entities then took 4.29 s of the 5 s statement limit. The code before this change took 3.57 s there.

## Together with pull request 188

- The sweep of the waiting turns deletes one batch in each transaction. So no row delete follows the graph lock there.
- A PostgreSQL test runs the real entity writer and the real sweep at the same time. It fails when two batches run in one transaction.
- When PostgreSQL ends the sweep because of a deadlock, the sweep goes on with the other users and reports the error. The next scheduled sweep deletes the rest, by default after about one hour. A test calls the sweep a second time and checks that no row is half deleted.
- The archive file gave 52 passed on PostgreSQL. Twelve sweep, erase, census and graph files gave 399 passed.

## Tests

- Entity values, relations, entity cleanup and command on SQLite: 79 passed, from before the merge.
- Wait file, hidden rows and archive on PostgreSQL: 52 passed. Query plan file and entity values: 17 passed. Advisory lock file: 41 passed, from before the merge.
- Session erase limits and reader census: 152 passed, from before the merge.
- 73 deliberate faults in the new code each made a test fail. The last run of most of them was before the last changes.
- `ruff check` and `mypy`: no finding. The full suite: left to CI.

## Review

- The first review asked for a revision. It compared all six delete paths with a simple model on 900 random graphs and found no wrong row.
- It found that the new times made a delete slow on SQLite and stopped a retention batch on PostgreSQL. It also found that no test held the bound of 100,000 rows. All three points are fixed.
- The second review found no wrong result. It found that no test held two cases of the time limit of a lock wait, and one needless read. Both are fixed.
- The third review approved the code before the merge of pull request 188.

Revision cycles: 2

## Limits

- An erase that runs at the same time as the enrichment of a memory leaves that memory without entities. This behavior is older.
- On SQLite, an old relation can name an id that a new memory took. It looks supported, so the command keeps it.
- An old process and a new process use different lock keys, so stop each old process first.
- Relations from before this change stay until the command runs.
- A project delete on PostgreSQL takes about 1.5 times as long as before.
- The dry run of the command reads all mentions one time for each user.
