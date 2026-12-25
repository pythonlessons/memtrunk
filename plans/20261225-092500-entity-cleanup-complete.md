# Completion report: entities and relations after a delete

**Plan:** `20261225-034500-entity-cleanup-plan.md`
**Branch:** fix/entity-cleanup
**Issues:** #88, #90, #92, #91, #89

Test gate: targeted (the files below), full suite left to the CI of the pull request. The pull request holds the verdict of the review.

## Result

1. **Relations (#88).** Each path that deletes memory rows ends with one closing step, `graph.close_delete`. It takes the deleted ids out of the relations, deletes a relation with no remaining source, and deletes the entities that nothing names. It looks for a relation without a lock first, because most deletes touch none.
2. **Kept entity (#90).** The first and last seen times come from the memories that still mention the entity. The name and the type stay, and the README states what a name can still show.
3. **Tests (#92).** They cover retention and then a session erase with graph rows, and the entities across the chunks of the hidden row delete. The code was already right there.
4. **Command (#91).** `memtrunk-memory entities prune` counts the graph rows that no stored memory supports. Only `--delete` removes them.
5. **Lock (#89).** The graph lock covers one user. A wait for the graph lock or for the erase lock of a delete can take 30 seconds, and the statement limit then returns to its old value. The enrichment writes the mentions of at most 10 memories of one user in one transaction, and it tries a failed one again, three attempts in all.

## Changes for the session erase

- The bound is 100,000 memory rows, not 200,000. At 200,000 rows, one statement took up to 4.7 s of the 5 s statement limit.
- At 100,000 rows with 10,000 relations and 5,000 restated rows, the erase took 25.6 s on PostgreSQL 16, and its longest statement took 0.98 s.
- The add-on is always called before the first graph lock. A test records the order.

## Proof on the old code

- #88: the relation and both entity names stayed after a project delete and after a delete of the rows with no project.
- #90: a kept entity kept the time of the deleted memory.
- #89: a delete of one user timed out behind a writer of another user. A wait longer than the statement limit failed. An enrichment batch next to a project delete failed.

## Tests

- Wait and lock files on PostgreSQL: 45 passed, exit 0.
- Relation, command, entity, archive and hidden row files on SQLite and PostgreSQL: 91 passed, exit 0.
- Wait file and session erase limits: 49 passed, exit 0. Relations and session erase limits after the last change: 55 passed, exit 0.
- `ruff check`: exit 0. `mypy` and the full suite: left to CI.

## Limits

- An erase that runs at the same time as the enrichment of a memory leaves that memory without entities. This behavior is older.
- On SQLite, an old relation can name an id that a new memory took. It looks supported, so the command keeps it.
- An old process and a new process use different lock keys, so stop each old process first.
- Relations from before this change stay until the command runs.
