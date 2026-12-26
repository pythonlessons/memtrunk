## Plan: a turn with no project keeps its place after retention

A turn with no project belongs to the nearest earlier turn of its session that has a project. The retention sweep can delete that earlier turn first. Then the turn with no project moves to an older turn, which can be a turn of another project. A digest can then read it there, also when the user switched Deep memory off for its own project.

**Issue:** 258
**Branch:** fix/keep-the-place-after-retention
**Autonomy:** L3 (the owner chose the rule)
**Test gate:** targeted
**Migration:** `0027_placed_project`

**Phases: 1**

1. **Phase 1: store the place before the delete**
    - **Objective:** Before the retention sweep deletes a turn, it stores the place of that turn on the waiting turns with no project that belong to it. The place is stored apart from the project. So the repair makes no text visible to more people.
    - **The rule:** The place of a waiting turn is its own project, else its stored place, else the project of the nearest earlier turn or digest. A retention batch changes the place of no waiting turn. The digest, the Deep memory switches, the retention and the erase read the place. Recall, the console, exports, counts and the project pool read the project only.
    - **Risk:** HIGH. The change decides which project a stored text belongs to, so it decides who may read it. It adds one column to three tables.
    - **Files-touched:** `memory/memtrunk_memory/shared/models.py`, `shared/data_migration.py`, `migrations/versions/0027_placed_project.py`, `repositories/stored_places.py`, `erased_turns.py`, `unread_turns.py`, `session_memory.py`, `parked_turns.py`, `capture_inbox.py`, `retention_skip.py`, `ingestion/parked_expiry.py`, `ingestion/scope_expiry.py`, `_facade/erasure.py`, `admin/sessions.py`, the tests, `memory/README.md`, `docs/upgrading.md`, `CHANGELOG.md`
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. A session holds a turn of project A (on), then a turn of project B (off) that goes with no digest, then a turn with no project. After a sweep, no digest reads the third turn for project A.
        2. The other way round, with A off and B on, the third turn stays and belongs to B.
        3. The write and the delete are in one transaction. When the delete fails, no place is stored.
        4. A turn that a recall or a hold keeps still places its later turns.
        5. The result is the same with a small and with a large budget, in both retention modes and with both actions.
        6. A batch with no such session costs at most one more statement.
        7. The rule that parked turns wait for the normal expiry of their session goes away when the new rule makes it needless.
        8. No member of a project pool gets the raw text of such a turn that the member did not get before.
        9. The own recall, the console, the counts and the exports give the same answer for each turn that stays.
        10. A delete of a project takes, or clears, each stored place of the project.
