# Completion report: a turn with no project keeps its place after retention

**Plan:** `20261226-040500-keep-place-after-retention-plan.md`
**Branch:** fix/keep-the-place-after-retention
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/260
**Issue:** 258

Test gate: targeted, full suite left to the CI of the pull request.

## Result

A turn with no project belongs to the nearest earlier turn of its session that has a project. Before, retention could delete that earlier turn. Then the turn passed to an older project, and a digest could read it there, also when its own project was switched off.

1. **Retention stores the place first.** Before a batch deletes a turn, it stores the place of that turn on each waiting turn with no project that belongs to it. The write and the delete are one transaction.
2. **The place is not the project.** It is the new column `placedProject`. No recall, console view, count of stored rows, export or project pool reads it.
3. **A failure deletes nothing.** While an erase of a user runs, a batch that must store a place for that user leaves the rows of that user. The rows of the other users expire.
4. **An erase of a project follows the place.** It writes the project on the turns that it deletes. For a turn that it keeps, it stores the place only.
5. **The parked turns no longer wait** for the normal expiry of their session, or for a later turn of their session.
6. **A digest checks the place before it stores.** A delete during the model call can change the place with no change of the row. The digest then stores nothing, and a later run reads the turns in their new place. A sweep that stores the same place keeps the paid digest.
7. **One order places a turn.** At one time a turn with a project ranks first, then a digest, then a turn with a stored place. So a delete changes only the turns that the deleted row placed.

Migration `0027_placed_project` adds one nullable column to three tables. It has no index and rewrites no table. There is no new setting. There is no extra statement for the order.

## What the stored place changes

- Recall, the console, the counts of stored rows, the exports and the project pool show each turn that stays as before.
- The digest and the Deep memory switches treat the turn as before the delete of its earlier turn.
- In the mode `active-days`, the day of the turn counts for its place. So it can expire sooner or later than before.
- The session list of a project also lists a session whose only turns of the project are turns with that stored place. It keeps its limit of 200 sessions.
- In the mode `active-days`, the day also moves the cutoff of the project. So other turns of the project can expire sooner.
- On PostgreSQL, the enrichment holds a share lock on each captured turn that it stores a row for. The enrichment and the sweep lock captured turns in the order of their id.
- A digest takes the erase lock before its first insert. So an erase waits from there to the commit of the digest. No model call runs in that time.
- A batch that must store places locks the rows that it deletes first.

## Upgrade

1. Stop each old process.
2. Upgrade the database.
3. Start the new version.

The new version fails on the old schema on PostgreSQL. An old version works on the new schema, but it ignores each stored place, so the fault returns for those turns.

## Cost

A batch with no turn that needs a place makes one more statement. A test holds this for six cases.

A digest write runs one more placing pass. On PostgreSQL 16, with version 0.33.0 of the package and a session of 20,000 turns, one placing pass took 68 ms. It took 49 ms on `develop`.

The count of the waiting work keeps its limit of 2 seconds. A count that takes more time shows the stored counts only.

## Evidence

- The author ran tests with a direct script and not with pytest, on SQLite. Some also ran on a throwaway PostgreSQL 16 server with pgvector.
- On PostgreSQL, 8 retention cases of the PostgreSQL file passed, with the migration on filled tables and the order of the lock, the write and the delete. 2 graph lock cases of the archive file passed. 58 new cases that use SQLite by default passed there too.
- Two tests hold that a sweep changes the place of no waiting turn, in 40 random sessions and in 150 sessions with many rows of one time.
- One PostgreSQL test holds that a sweep and an enrichment of one turn see each other. It fails without either lock.
- Two PostgreSQL tests hold the order of those locks, for two users and for more than one statement. Each fails with the old order.
- One test holds that no member of a pool gets the text after a sweep, and after a project delete that keeps the turn.
- Two censuses fail when new code reads the memory table, or copies a row, with no entry.
- `ruff check` and `mypy` pass.

No local run with pytest was done. The full suite is left to the CI.

## Review

The pull request holds the verdict for the last commit.

Revision cycles: 3

Reflection rows written: 3

## Known limits

- A turn with no project that memory stores after its earlier turn expired takes the place of the last turn before it that has one. When no turn has the expired place, it goes to an older project. When a digest and a turn with a stored place have one time, it goes to the project of the digest.
- A turn that moved in an older version keeps its wrong place, and nothing can tell it apart.
- An erase of a project in an earlier build of this version could write another project on a turn that it kept. This was a waiting memory turn with no project that the stored turns put in the erased project, while a newer captured or archived turn named the other one. Such a turn now looks like each other turn of that project.
- A deadlock with the job that stamps agent reports is possible in a very narrow case. PostgreSQL then ends one of the two, and it runs again later.
- The age delete of the capture inbox removes turns in no fixed order. So a deadlock with a sweep that stores places is possible in a narrow case. PostgreSQL then ends one of the two, and it runs again later.
- In the mode `calendar-days`, one statement serves all users. So a read that fails for one user stops that batch for all of them, until a later sweep.
- The public function `session_memory_delete_by_project` still does not take a turn with no project and no stored place whose earlier turn it deletes. Issue 259 covers it.
