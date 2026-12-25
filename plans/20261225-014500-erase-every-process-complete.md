# Completion report: an erase reaches the saved recall blocks of every process

**Issues:** https://github.com/pythonlessons/memtrunk/issues/136 and https://github.com/pythonlessons/memtrunk/issues/143
**Plan:** the plan file with the same name
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/176

## Result

- On PostgreSQL, the transaction of an erase also stores an erase mark for the user. Each process reads the marks before it sends a saved block, and it drops a block whose mark changed.
- There is no message between processes and no migration. The marks are at most 64 rows of the settings table.
- `clear_saved_blocks_on_commit` is a new public function for a host that deletes memory rows itself.
- With project sharing, a note of another member shows `~` in place of a home folder at the start of a path.

## Evidence

- The review ran each kind of erase in a real second process. No side request, hop, saved block or subagent copy sent an erased row after it.
- The two PostgreSQL files that hold the new cases are in the list of the CI job.
- SQLite runs the same statements as before. A fixed sequence of 221 statements was equal.
- On PostgreSQL, a request that uses saved blocks reads the marks once. `memory_recall` reads none.
- The home folder pattern is linear up to 400,000 characters of hostile text.
- Each guard has a mutant that makes a test fail.
- Test gate: targeted, full suite left to the pipeline of the pull request.

## Limits

- A recall that is in flight can send an erased row one time.
- A process with an older version writes no mark and reads none. SQLite has no marks.
- An erase through an engine that memtrunk does not know stores no mark.
- Two users can share a mark number. An erase of one then costs the other one a new recall.
- A name in normal text stays visible. Some path forms stay or change too much. The README lists them.
- Nobody measured the time of the read on a quiet host. At a high load, the median was 26 ms, and an empty query on the same path took 22 ms.

Revision cycles: 1
Reflection rows written: 1

## Follow-ups

None.
