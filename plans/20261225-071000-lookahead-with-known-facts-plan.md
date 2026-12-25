## Plan: early digest calls while known facts are on

The setting `consolidationLookahead` starts the digest calls of the next sessions early. It has no effect while a digest prompt shows known facts. This change lets it work with the default prompt, and the stored result stays the same for each value of the setting.

**Issue:** 123
**Branch:** feat/lookahead-with-known-facts
**Autonomy:** L3 (the owner chose this way and set the conditions)
**Test gate:** targeted
**Migration:** none

**The risk that the issue does not name**

A prompt shows only current facts of its own session. A digest of another session can still correct such a fact and close it. In claim order the correction is stored first, and the later prompt does not show the old fact. An early call starts before that, so its prompt can show the old fact.

**Phases: 1**

1. **Phase 1: an early call that is checked before it is stored**
    - **Objective:** Digests of different sessions of one user overlap with known facts on, and the stored result equals the sequential run.
    - **Risk:** HIGH. A mistake can store a fact that was corrected or erased, or repeat a paid call.
    - **Files-touched:** `memory/memtrunk_memory/ingestion/consolidation.py`, a new module next to it, `memory/memtrunk_memory/repositories/session_memory.py` (only `top_known_facts`), `memory/tests/test_consolidation_lookahead.py`, a new test file, `memory/README.md`, `docs/self-hosting.md`, `CHANGELOG.md`
    - **Parallel-safe:** no. It depends on the change of the digest queue and its cost
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. With known facts on, digests of different sessions of one user overlap. The stored result is the same for each value of the setting.
        2. Two jobs of one session never overlap.
        3. The store transaction reads the known facts again, after the lock that an erase also takes and before its first insert. It compares the ids and the texts in order. A new fact is a difference too.
        4. The transaction reads the consent and the sources first. After a switch that went off or an erase, the early result is dropped and no second call follows.
        5. Each dropped call is charged one time. When the daily cap is reached then, the job waits as it does today.
        6. A log line and a counter show how often an early result was dropped, with no text.
        7. The documents say that the stored result is the same for each value, and that a value above 1 can cost a few more calls. The default stays 1.

**Decision**

- A correction that commits after the second read and before the commit of the digest changes nothing. The sequential run has the same case, because it reads the facts before its call.
