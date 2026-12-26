## Plan: a turn with no project keeps its project after retention

A turn with no project belongs to the nearest earlier turn of its session that has a project. The retention sweep can delete that earlier turn first. Then the turn with no project moves to an older turn, which can be a turn of another project. A digest can then read it there, also when the user switched Deep memory off for its own project.

**Issue:** 258
**Branch:** fix/keep-the-place-after-retention
**Autonomy:** L3 (the owner chose the rule)
**Test gate:** targeted
**Migration:** none

**Phases: 1**

1. **Phase 1: write the project before the delete**
    - **Objective:** Before the retention sweep deletes a turn, it writes the project of that turn on the waiting turns with no project that belong to it. The project delete does this already since issue 151.
    - **Risk:** HIGH. The change decides which project a stored text belongs to, so it decides who may read it.
    - **Files-touched:** `memory/memtrunk_memory/repositories/session_memory.py`, `memory/memtrunk_memory/repositories/erased_turns.py`, `memory/memtrunk_memory/repositories/parked_turns.py`, `memory/memtrunk_memory/ingestion/parked_expiry.py`, `memory/memtrunk_memory/ingestion/enrichment.py`, `memory/tests/test_sweep_scopes.py`, `memory/tests/test_deep_scope_answers.py`, a new test file, `memory/README.md`, `CHANGELOG.md`
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. A session holds a turn of project A (on), then a turn of project B (off) that goes with no digest, then a turn with no project. After a sweep, no digest reads the third turn for project A.
        2. The other way round, with A off and B on, the third turn stays and belongs to B.
        3. The write and the delete are in one transaction. When the delete fails, the project is not written.
        4. A turn that a recall or a hold keeps still places its later turns.
        5. The result is the same with a small and with a large budget, in both retention modes and with both actions.
        6. A batch with no such session costs at most one more statement.
        7. The rule that parked turns wait for the normal expiry of their session goes away when the new rule makes it needless.
