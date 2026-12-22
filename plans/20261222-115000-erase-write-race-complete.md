**Issue:** https://github.com/pythonlessons/memtrunk/issues/60

## Plan Complete: Discard derived rows when an erase commits during a model call

An erase that commits while a worker waits for a model call no longer leaves erased source text in new rows. This holds for the session erase, the project erase and the user purge, on SQLite and on PostgreSQL. The pull request of the branch `fix/erase-write-race` holds the review record.

**Phases Completed:** 1 of 1
1. Phase 1: guard every derived write

**What changed**
- `repositories/erase_guard.py` is new. It holds the user lock and the source check.
- Each erase takes the lock first. Each writer in the plan table checks its sources in its write transaction, after its last model call.
- A writer never waits for the lock. When an erase runs, the writer discards its rows.
- The check compares the content and other columns, so a reused SQLite id does not count as a source.
- The user purge deletes the sources before the rows that derive from them.
- No migration.

**Review**
- An independent review of the first commit returned APPROVED with seven MINOR findings. It read the code and ran no test.
- The next commit fixes the wording of the changelog, a docstring, the `reported` count of the dedup sweep, the SQLite busy timeout of the race tests and the plan header. It also states the lock rule for a caller that builds its own project erase.
- Two findings became issues. The review of the final commit is on the pull request.

**Verification before the review fixes**
- The race tests failed on the unchanged code: 98 of 119 cases. The other 21 are controls or cases that an existing check covers.
- Targeted SQLite set: 3333 passed, 17 skipped.
- `test_memory_retention_pg.py` and `test_subagent_turn_facts_pg.py` on PostgreSQL 16: 53 passed.
- 29 mutants ran. Each one failed at least one test.
- `ruff check` and `mypy` passed.
- The other PostgreSQL files ran on an earlier state. Some cases reached a time limit on a busy host and passed in a second run.
- The review fixes have no local test run. The pull request pipeline runs every suite on them before the merge.

**Follow-ups**

| Item | Risk | Issue |
|---|---|---|
| A model that repeats a known fact can store erased text of another session | MEDIUM | https://github.com/pythonlessons/memtrunk/issues/93 |
| An add-on hook that writes after a model call has no erase check | MEDIUM | https://github.com/pythonlessons/memtrunk/issues/94 |
| A user purge that stops part-way can leave child rows that a reused SQLite id inherits | LOW | https://github.com/pythonlessons/memtrunk/issues/95 |
| A discarded digest can lose the adjudicator charge when the spend buffer is off | LOW | https://github.com/pythonlessons/memtrunk/issues/96 |
| More writes by an id that was read before a model call | MEDIUM | Comment on https://github.com/pythonlessons/memtrunk/issues/70 |

**Limits**
- The changelog entry lists the limits that remain.

Test gate: targeted, full suite left to the MR pipeline

Reason: `CLAUDE.md` declares `Test gate: targeted` and a CI pipeline.
