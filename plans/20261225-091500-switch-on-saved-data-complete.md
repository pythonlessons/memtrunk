# Completion report: the recall switch on saved blocks, entity tools and direct writes

**Issues:** https://github.com/pythonlessons/memtrunk/issues/181, https://github.com/pythonlessons/memtrunk/issues/182 and https://github.com/pythonlessons/memtrunk/issues/183
**Plan:** the plan file with the same name
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/210

## Result

- A saved recall block records the project of each of its rows. When recall is off for one of these projects, no part of the block goes out. With project sharing, the project of each pool that the session searched counts too.
- While a project is off, `memory_entities` and `memory_graph` show an entity or a relation only when a note behind it is in a project with recall on, or has no project. A count holds those notes only.
- A direct write follows the switches of parent folders and project links, as recall does.
- The rule for `own_rows_only` and this rule hold together for one saved block.

## Evidence

- Two members keep one repository in two directories. After one of them turns recall off, each door of that member gives or writes nothing of the project: the saved block, a new recall, the entity tools and a direct write. The doors of the other member stay open.
- The reviews ran 31 mutants of their own choice. A test failed for 30 of them. The one that no test caught changes no output, only the cost.
- Before the last fix, a probe of the review ran 493 random requests and 162 hops. It used requests with and without `own_rows_only`, random switches, two members, and auth on and off. No row of a project that is off went out, and no block of the wrong kind.
- The review found that the number of a row of another member could stay in the id list after the switch. No text went out. The ledger now records the project of the pool, and a test covers each case.
- The change has 49 mutants of its own guards. A test failed for 47 of them. Two mutants of the last fix must run again, because their tests had a wrong ranking of the test rows in the first run. These two are "a pooled recall records no pool project" and "a search without a pool records the project".
- For a call with no project, on SQLite, the number of SQL statements of one tool call is equal for 5 and for 50 projects. A test pins the two "Now" columns:

| Call | Before | Now, nothing off | Now, one project off |
|---|---|---|---|
| `memory_entities` | 2 | 3 | 4 |
| `memory_graph` | 3 | 4 | 8 |

- A call that names a project ran two more statements before. On PostgreSQL, `memory_graph` with a project off runs one more statement.
- `memory_graph` reads relations in pages of 200. Each further page costs three statements while the limit is not full. With 500 closed relations and an open center, the call ran 14.
- The CI ran all test files on SQLite, and its fixed list of files on PostgreSQL.
- Test gate: targeted, full suite left to the pipeline of the pull request.

## Limits

- While a project is off, an entity with no mention does not show.
- The name and the type of an entity, and the weight and validity times of a relation, can come from a note of a project that is off.
- The `project` argument of the entity tools matches the exact stored key. It does not join linked keys.
- While a project is off, the times of an entity come from the times of its notes. With no project off, they are the stored times, and a stored time can be the time of a write.
- `memory_status` counts all entities and relations of the user.
- In local mode, when memory cannot read the switches, a saved block goes out, as a new recall does.

Revision cycles: 2
Reflection rows written: 2

## Follow-ups

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| The time limit test of a waiting recall can fail on a slow runner | debt | LOW | agent-ok | `memory/tests/test_recall_places.py:401` | ghcp-dedupe-c0306021d6b3 | https://github.com/pythonlessons/memtrunk/issues/243 |
| entity_subgraph limits relations without an order | bug | LOW | agent-ok | `memory/memtrunk_memory/repositories/stats.py:495` | ghcp-dedupe-3d37b0243f65 | https://github.com/pythonlessons/memtrunk/issues/216 |
