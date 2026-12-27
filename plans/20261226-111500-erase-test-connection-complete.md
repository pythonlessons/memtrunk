# Completion report: the tests of an erase during a recall use separate connections

**Plan:** `20261226-101000-erase-test-connection-plan.md`
**Branch:** fix/erase-test-connection
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/261

Test gate: targeted, full suite left to the CI of the pull request.

## The fault

A test runs an erase while a recall waits. It used an in-memory SQLite database, where all sessions share one connection. When a read session of the recall closes, it sends a rollback on that connection. This also ends the transaction of the erase.

- With a savepoint, the erase then fails with `no such savepoint: sa_savepoint_1`. One CI run failed in this way.
- With no savepoint, the erase reports success and deletes nothing. The old tests could pass in that case.

## A real install does not have it

A real install uses a SQLite file, and the engine gives each session its own connection. The same forced order gave no error there, and the delete was complete. A second process could not write during the erase. An error inside the savepoint brought all rows back.

**One exception:** a host can pass its own engine with `use_memory_engine`. If all sessions of that engine share one connection, a delete can get lost. The package did not document or refuse this. The docs of the function now state the rule. There is no check in the code.

## Result

1. The new fixtures `install_engine` and `install_session` give the connection setup of a real install.
2. Each test that runs a second session beside a waiting recall or hop uses them.
3. Each erase in these tests is checked. A row must be there before it, and none after it. The test of a cancelled erase, with its four cases, has no such check, because a cancel does not finish the erase.
4. The gate of these tests refuses a shared connection.
5. A new test forces the order: a read session closes while the erase holds its savepoint.
6. The helper `link_keys` held a write open while a second session wrote. It now commits after each step.

No retry, no skipped test and no change of the behavior of the package.

## Evidence

| Check | Result |
|---|---|
| The ten changed or affected test files, Python 3.12 | 539 passed, exit 0 |
| `delete_project` on the shared connection with the forced order | fails: `The erase did not remove its rows.` |
| `remove_session_memory` on the shared connection, savepoint released | fails: `The erase did not remove its rows.` |
| `remove_session_memory` on the shared connection, inside the savepoint | fails: `no such savepoint: sa_savepoint_1` |
| The same three cases on a file | pass |
| The guard test without the refusal | fails |

The changed tests take about 8 seconds more in total. `ruff check` passes.

## Review

The pull request holds the verdict for the last commit.

Revision cycles: 0

Reflection rows written: 0

## Follow-ups

| Item | Result |
|---|---|
| One test of the recall totals loop has the same setup | Comment on issue 255 |
