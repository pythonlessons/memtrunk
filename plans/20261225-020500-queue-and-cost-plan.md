## Plan: the digest queue and the daily spend

Three findings about the digest queue and its cost. Each one gets a test that fails first.

**Issues:** 114, 118, 153
**Branch:** fix/queue-and-cost
**Autonomy:** L3 (the owner granted it before the start)
**Test gate:** targeted
**Migration:** none

**Phases: 1**

1. **Phase 1: the three fixes**
    - **Objective:** Each model call of the mining stage counts for the daily spend. A cancel leaves no job claimed. A project whose digest fails does not hold back the other projects of its session.
    - **Risk:** HIGH. A mistake can repeat a paid call, hide a cost or keep a job from its end.
    - **Files-touched:** `memory/memtrunk_memory/ingestion/consolidation.py`, `memory/memtrunk_memory/ingestion/project_run.py`, `memory/memtrunk_memory/repositories/consolidation_jobs.py`, `memory/memtrunk_memory/repositories/session_memory.py` (only the read of old digests), a new module for the spend of the mining stage, the tests of these modules, `memory/README.md`, `CHANGELOG.md`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. Each extraction call of the mining stage adds its cost to the daily spend one time, also when the call fails or a cancel ends it. (114)
        2. The mining stage starts no group for a user whose daily cap is reached or whose spend cannot be read. A group that started makes its second call. The old digests of that user stay for a later run, and they do not hold back other users. (114)
        3. A cancel during the charge of a discarded digest releases the job. The test fails and does not hang when the charge never starts. (118)
        4. After a counted failure of one project, the next attempt takes another due open project of the session. (153)
        5. A success of another project does not reset the failures of the failing project. Its failures still end in the dead state, and the limit of the revives still holds. (153)

**Decisions**

- The job keeps the project of its last counted failure in the column `project`, which exists already. So no migration is needed.
- The window that moves ahead after failures belongs to the failing project only. Another project starts at its oldest turn.
