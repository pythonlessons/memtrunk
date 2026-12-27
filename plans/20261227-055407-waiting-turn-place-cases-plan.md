## Plan: Keep waiting turns in place and steady the count tests

Fix the enrichment and archive sweep cases of issue 268, and give the archive sweep the places lock. Document the two cases that stay. Stop the count tests of issue 253 from reading a real time limit.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/268
**Batch:** https://github.com/pythonlessons/memtrunk/issues/268, https://github.com/pythonlessons/memtrunk/issues/253
**Worktree:** `.claude/worktrees/waiting-turn-place-cases`
**Branch:** `fix/waiting-turn-place-cases`

**Autonomy:** L3 (unattended policy `on`, CLAUDE.md:25)

**First read of the issue comments:** 2026-12-27T04:48Z. Issue 268 had three comments. Issue 253 had one comment.

**Assumptions**
- The triage note on issue 268 is data. It suggests a fix for cases 1 to 3 and a document for case 4.
- Case 1 gets a document, not a fix. A sweep stores a place only on a turn that exists. A fix needs new stored data, so it needs a schema change.
- Commit `09238d3` already gave the named test of issue 253 a 600 second limit. The test still reads a real clock. Sibling tests still use the 2 second limit.

**Phases 1**
1. **Phase 1: Fix the place loss cases and remove the clock from the count tests**
    - **Objective:** A waiting turn keeps its place when the archive sweep deletes, and when enrichment meets a sweep. The count tests do not depend on the speed of the runner.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `memory/memtrunk_memory/repositories/session_memory_archive.py` (70 lines)
        - `memory/memtrunk_memory/repositories/erased_turns.py` (450 lines)
        - `memory/memtrunk_memory/repositories/stored_places.py` (93 lines)
        - `memory/memtrunk_memory/repositories/erase_guard.py` (262 lines)
        - `memory/memtrunk_memory/ingestion/enrichment.py` (1570 lines, one line changes in place, no growth)
        - `memory/tests/test_keep_place_retention.py` (436 lines)
        - `memory/tests/keep_place_pg_cases.py` (285 lines)
        - `memory/tests/places_lock_pg_cases.py` (167 lines)
        - `memory/tests/test_advisory_lock_pg.py` (497 lines, one import name, stays at or under 500)
        - `memory/tests/conftest.py` (457 lines)
        - `memory/tests/test_erase_of_waiting_turns.py` (229 lines)
        - `memory/tests/test_stored_place_writes.py` (254 lines)
        - `memory/README.md`
        - `CHANGELOG.md`
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - Case 2: enrichment and a sweep of one captured turn give no memory row without its place, in both orders.
          CHECK: the PostgreSQL run of `tests/test_memory_retention_pg.py` in `memory/`
          EXPECT: exit 0 and no skipped test
        - Case 3: the archive sweep stores the place of a waiting turn before it deletes the earlier archived turn.
          CHECK: `python -m pytest -q tests/test_keep_place_retention.py` in `memory/`
          EXPECT: exit 0
        - Lock: the archive sweep takes the places lock, and it does not deadlock with a memory sweep.
          CHECK: the PostgreSQL run of `tests/test_advisory_lock_pg.py` in `memory/`
          EXPECT: exit 0 and no skipped test
        - Cases 1 and 4: `memory/README.md` says why each case stays.
        - Issue 253: no count test reads a real time limit, except a test that sets the limit itself.
          CHECK: `grep -rn '_COUNT_SECONDS' tests` in `memory/`
          EXPECT: one shared fixture and only the tests that force a timeout
        - `memory/tests/test_memory_retention_pg.py` (765 lines) does not change.
    - **Tests to Write:** one archive sweep case, one busy user case for the archive sweep, the two orders of enrichment and sweep, one archive sweep lock case.
    - **Testing approach:** test-first. Each new test fails on the base code.
    - **Steps:**
        1. Write the failing tests.
        2. In `erase_guard.surviving_turns`, add a `hold` option. Lock the captured turns after all erase lock tries and before the existence reads.
        3. In `stored_places.py`, move the share lock loop into one function that `carry_places` also calls.
        4. In `enrichment.py`, pass the option.
        5. In `session_memory_archive.delete_older_than`, call `keep_places` before the delete.
        6. In `erased_turns.py`, support the archive model in `keep_places` and `_store_places`.
        7. Add one fixture to `memory/tests/conftest.py` that removes the count time limit. Delete the three 600 second patches.
        8. Update `memory/README.md` and add a `Fixed` entry to `CHANGELOG.md`.

**Lock order after this change**

| Transaction | Lock order |
|---|---|
| Memory batch | places, erase shared (try), memory rows, captured rows, place writes, delete, graph |
| Parked batch | mirror rows of the user, then as the memory batch |
| Capture batch | places, erase shared (try), captured rows by id, place writes, delete |
| Archive batch (new) | places, erase shared (try), captured rows by id, place writes (memory, archive, captured), delete |
| Enrichment (changed) | erase shared (try), captured rows shared by id, memory insert |
| Erase | erase exclusive, row writes and deletes, graph. No places lock. |
| Digest stamp | erase shared (try), memory rows in id slices |
| Agent report source read | memory and captured rows of turns that have a project |
| Mention pass | erase shared (try), memory rows key share, graph |

**Phase 1 outcome**
- Verdict: `APPROVED` after one revision cycle. The first verdict was `NEEDS_REVISION` for two missing tests, one wrong README sentence and the missing lock table.
- Files: the planned files, plus `memory/tests/test_memory_archive_sweep.py` and `memory/memtrunk_memory/shared/extensions.py`.
- The integration branch moved to `1ca87fc` during the phase. The sync follows the phase.

**Risks/Followups**
- A capture sweep with no waiting turn deletes in plan order. Enrichment locks captured turns in id order. The two can deadlock. `carry_places` allows this today. `memory/memtrunk_memory/repositories/erased_turns.py:275`
- The archive table has no session index. The archive sweep now reads places for each batch. The cost on a large archive is not measured.
- `_write` updates rows in project groups. The archive sweep now joins this path.
