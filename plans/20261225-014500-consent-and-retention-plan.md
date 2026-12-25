## Plan: consent and retention of waiting turns

Four findings about turns that wait for a digest and about their retention. Each one gets a test that fails first.

**Issues:** 151, 152, 154, 155
**Branch:** fix/consent-and-retention
**Autonomy:** L3 (the owner granted it before the start)
**Test gate:** targeted
**Migration:** none

**Phases: 1**

1. **Phase 1: the four fixes**
    - **Objective:** No digest reads a turn of an erased project. Retention reaches each closed project of each user, and enrichment makes no row that retention deletes again.
    - **Risk:** HIGH. The change decides which text goes to a model provider and which text is deleted.
    - **Files-touched:** `memory/memtrunk_memory/repositories/unread_turns.py`, `memory/memtrunk_memory/repositories/parked_turns.py`, `memory/memtrunk_memory/repositories/enrichment_backlog.py`, `memory/memtrunk_memory/ingestion/parked_expiry.py`, `memory/memtrunk_memory/ingestion/enrichment.py`, `memory/memtrunk_memory/ingestion/backlog_cursor.py`, `memory/memtrunk_memory/admin/projects.py`, `memory/memtrunk_memory/admin/sessions.py`, new modules next to them, the tests of these modules, `memory/README.md`, `CHANGELOG.md`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. After an erase of project B, a turn with no project that belonged to B and that no digest read is erased too. No digest of project A reads it. A test covers the order A, B, turn with no project, erase of B. (151)
        2. One sweep expires the old turns of each closed project of a session, inside the limit of the batch. A turn of an open project stays. (152)
        3. Enrichment makes no row for a turn that the memory retention would delete. A test with a short memory retention and a long capture retention runs two cycles and finds no new row. A turn that no digest covers yet still gets its row while consolidation is on. (154)
        4. A failed read for one user leaves the expiry of the other users running in the same sweep. The log names the type of the error and no text of a turn. (155)

**Decisions**

- The erase of a project first gives the project to the waiting turns that belong to it, in the same transaction. Each delete that follows then finds them by the project. So no delete function changes.
- A turn with no project that a digest read already stays in the group with no project. No digest reads it again.
- Retention forgets a turn after a digest covers it. So with consolidation on, enrichment skips an old turn only when a digest covers it or when no digest will ever read it.
