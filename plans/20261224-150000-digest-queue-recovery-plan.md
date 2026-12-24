## Plan: Background processing that recovers and respects each switch

Five changes make the digest queue safer. A very long session needs several runs. A dead job gets a limited number of later chances. Text of a client program is not digested. A project switch also holds for linked projects. A turn that waits behind such a switch expires by the normal retention rule.

**Branch:** feat/digest-queue-recovery
**Autonomy:** L3 (the owner granted it before the start)
**Test gate:** targeted
**Migration:** `0026_consolidation_job_revive`

**Phases: 2**

1. **Phase 1: runs, revive and client text**
    - **Objective:** Bound one digest run, revive dead jobs and leave client text out of a digest.
    - **Risk:** HIGH. A mistake can lose a turn or repeat a paid call.
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. `consolidationMaxChunksPerRun` (default 12, 0 means no limit) bounds the chunks of one run. The rest stays in the queue and runs next. Every turn is digested one time.
        2. `consolidationDeadReviveMax` (default 5, 0 turns it off) and `consolidationDeadReviveBackoffSec` (default 3600) bound the revives. The delay doubles for each revive, up to 24 hours. A revived job gets one attempt.
        3. A turn that a client program wrote reaches no digest prompt and no source list. The turn itself stays, and retention can expire it.
2. **Phase 2: linked projects and waiting turns**
    - **Objective:** A project switch holds for linked projects, and a parked turn expires.
    - **Risk:** HIGH. The first point is a consent rule, and the second point deletes text.
    - **Parallel-safe:** no. It depends on phase 1
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. A project with no exact setting of its own is off when a project that is linked to it is off. This holds for the digest, the mining stages, the agent reports and the turn facts, at the start and at the check before the commit.
        2. A turn behind a closed project switch expires by `memoryRetentionDays`. A turn that waits for its digest for any other reason does not expire.
        3. A switch that a person opened again protects its waiting turns from the next sweep.

**Decisions**

- An exact setting of the project wins over a linked project, because the person chose it for this project. An inherited setting does not win over a linked project that is off.
- A linked project that is on turns nothing on. A digest costs money, so only a setting of the project itself or the default of an admin turns it on.
- A memory switch of the whole user or of an admin never expires a turn.
- The migration adds nullable columns and one column with a constant default. It rewrites no table and builds no index.

**Not in scope:** rule supersession, the chain rule of agent reports, their concurrency and their share of the spend.
