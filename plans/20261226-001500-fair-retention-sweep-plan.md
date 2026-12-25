## Plan: the retention sweep gives each project a turn and goes on sooner

The retention sweep handles one user and project after another in the mode `active-days`. It has 60 seconds. The order comes from the database, and each sweep starts at the front again. So on an install with very many projects the last ones can wait for ever. The sweep of the parked turns runs after it, so it can wait for ever too. The sweep of the parked turns also reads the switches of a user with more statements than it needs, and the next sweep starts after about one hour, also when work is left.

**Issues:** 251, 244
**Branch:** fix/fair-retention-sweep
**Autonomy:** L3 (the owner chose the repair)
**Test gate:** targeted
**Migration:** none

**Phases: 3**

1. **Phase 1: a measurement before the change**
    - **Objective:** Say how many projects and how many users with parked turns one sweep handles on PostgreSQL.
    - **Risk:** LOW
    - **Files-touched:** `memory/tests/test_memory_retention_pg.py`
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. The PostgreSQL job of the CI prints the statements and the time for each project, and for each user with parked turns.
        2. The measurement does not stay in the pull request when it takes more than a few seconds.

2. **Phase 2: a fair order for the normal sweep (251)**
    - **Objective:** Each user and project with old turns gets a turn after a bounded number of sweeps, and the parked turns get a part of each sweep.
    - **Risk:** MEDIUM. The change decides when text is deleted, and not which text.
    - **Files-touched:** `memory/memtrunk_memory/ingestion/enrichment.py`, `memory/memtrunk_memory/ingestion/parked_expiry.py`, `memory/memtrunk_memory/ingestion/scope_expiry.py` (new), `memory/memtrunk_memory/ingestion/sweep_line.py` (new), the tests of the retention sweep, `memory/README.md`, `CHANGELOG.md`
    - **Parallel-safe:** no (depends on phase 1)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. The pairs of user and project wait in a line, with the same rules as the users with parked turns. Both use the same code.
        2. A failed delete of one project does not stop the others. The sweep raises the first error at its end, as it does for the parked turns.
        3. One project with a very large backlog does not take the whole sweep while others wait.
        4. The parked turns get a part of the time and of the rows of each sweep, in both retention modes.
        5. A test with more projects than one sweep can handle, where some fail, some are slow and some get new old turns, shows the bound.
        6. The same turns are deleted and archived as before.

3. **Phase 3: fewer statements for the switches, and an early next sweep (244)**
    - **Objective:** A sweep handles more users with parked turns, and an unfinished sweep goes on after some minutes.
    - **Risk:** HIGH. The read of the switches decides whether text may expire.
    - **Files-touched:** `memory/memtrunk_memory/ingestion/consolidation_memory_gate.py`, `memory/memtrunk_memory/repositories/principals.py`, `memory/memtrunk_memory/ingestion/enrichment.py`, the tests of the gate and of the sweep, `memory/README.md`, `CHANGELOG.md`
    - **Parallel-safe:** no (depends on phase 2)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. One read of the switches of a user selects the principal row one time. Its answer is the same as before for each combination of the switches.
        2. Each delete transaction still reads the switches under its lock.
        3. When a sweep ends at its budget with work left, the next one starts after 5 minutes. When each waiting project and user had a turn and no row was deleted, the normal interval applies again. So an install with many projects does not sweep without end.
        4. The normal interval stays when it is shorter than 5 minutes.
        5. A measurement states the statements and the users for each sweep before and after.

**A large backlog of one user**

An import of old memories can give one user a very large number of old turns. Such a user gets one share in each turn: at most 20,000 rows or 10 seconds. While the line does not fit in one sweep, the user gets one turn for each round of the line. The time until the last row is gone is at most about:

`ceil(B / S) * ceil(N / m) * G`

- B: the old rows of the user, for one project
- S: the rows of one share, at most 20,000, and fewer when 10 seconds end first
- N: the users in the line
- m: the users that one sweep takes
- G: the time from one sweep to the next

When the whole line fits in one sweep, the user gets more shares in the same sweep, up to the budget of 200,000 rows and 60 seconds. This plan makes G about 6 minutes while work is left. Before, G was about one hour.
