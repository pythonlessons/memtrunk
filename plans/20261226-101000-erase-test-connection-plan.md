## Plan: the tests of an erase during a recall use separate connections

A test runs an erase while a recall waits. It uses an in-memory SQLite database, where all sessions share one connection. When a read session of the recall closes, it sends a rollback on that connection. This ends the transaction of the erase too. Then the test fails with `no such savepoint`, or it passes although the delete got lost.

A real install uses a SQLite file, and each session gets its own connection. The forced order of the same steps gives no error there, and the delete is complete.

**Branch:** fix/erase-test-connection
**Autonomy:** L3
**Test gate:** targeted
**Migration:** none

**Phases: 1**

1. **Phase 1: the connection setup of a real install**
    - **Objective:** Each test that runs two sessions at one time for an erase and a recall uses a file and the engine of the product.
    - **Risk:** LOW. Only tests change.
    - **Files-touched:** `memory/tests/conftest.py`, the tests that stop a recall or a hop with `_Gate` or `_ReportSearchGate`, `CHANGELOG.md`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. A test forces the order: the erase holds its savepoint while a read session of the recall closes. It fails on the shared connection and passes on the file.
        2. Each erase in these tests is checked: the rows of the erased user are gone.
        3. A gate refuses to run on a shared connection, so a new test cannot repeat the mistake.
        4. No retry, no skipped test and no change of product code.
