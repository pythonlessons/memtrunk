## Plan: Event retention hold for add-ons

An add-on can keep injection events from the age sweep. The sweep also stops deleting events before it has read the stored settings.

**Worktree:** none (a separate clone of this repository)
**Branch:** feat/event-retention-hold
**Started:** 2027-01-02T11:30:00Z

**Autonomy:** L3

**Phases 1**
1. **Phase 1: Hold seam and settings guard**
    - **Objective:** Add `MemoryExtension.event_retention_hold` and make the event sweep wait for the stored settings.
    - **Risk:** HIGH
    - **Files-touched:**
      `memory/memtrunk_memory/shared/extensions.py`
      `memory/memtrunk_memory/service_workers.py`
      `memory/memtrunk_memory/repositories/injection_event.py`
      `memory/memtrunk_memory/repositories/memory_injection_query.py`
      `memory/tests/test_event_retention_hold.py`
      `memory/tests/test_injection_event_sweep.py`
      `memory/README.md`
      `CHANGELOG.md`
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - With no add-on, the sweep deletes the same rows as before once the settings loaded.
        - With a hold, held events, their signals and their recall queries stay.
        - A hold that raises deletes nothing.
        - Settings that did not load delete no event.
        - A user purge still removes held rows.
    - **Failure cases:**
        - second run: the sweep deletes only rows that the hold does not cover.
        - second writer: a setting change during a tick applies from the next tick.
        - stop between two steps: each batch commits on its own, and held rows are never selected.
        - failed read: no age delete of events or recall queries happens in that tick.
    - **Tests to Write:** the cases of `memory/tests/test_event_retention_hold.py`
    - **Steps:**
        1. Write the failing tests.
        2. Add the field, the getter and the `keep` argument of the two deletes.
        3. Run the targeted tests and the red controls.
