## Plan: Drop found-row ids when recall goes off

The session id list keeps a project key for each found row. When recall is off for a key, the next checked request removes those ids. The saved block stays.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/254
**Worktree:** .claude/worktrees/found-row-projects
**Branch:** fix/found-row-projects

**Autonomy:** L3 (unattended policy on, CLAUDE.md:25)

**Test gate:** targeted. CI runs the full suite on the pull request.

**Assumptions**

- The removal is lazy. It happens at the next request that reads and checks the saved blocks. The saved block follows the same rule.
- A request that does not check the saved blocks does not use them. So the ids can wait in memory until the next check.
- The id list lives in process memory only. No stored data changes and no migration is necessary.

**Design choice**

- The issue suggests that the block records the project of each found row. That design drops a whole block for a row that the block does not show.
- A recall finds many more rows than a block shows, so that case can be common. `memory/tests/test_switch_and_own_rows.py` already requires that such a block stays.
- This plan records the project for each id instead. It removes only the affected ids, so no new block drop occurs.

**Phases**

1. **Phase 1: Record and forget the project of each found row**
    - **Objective:** A session keeps no id of a found row when recall is off for the project key of that row.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - memory/memtrunk_memory/injection/ledger_erase.py (393 lines)
        - memory/memtrunk_memory/injection/share_check.py (297 lines)
        - memory/memtrunk_memory/injection/ledger.py (519 lines, must not grow)
        - memory/memtrunk_memory/injection/recall_injection.py (1964 lines, must not grow)
        - memory/memtrunk_memory/injection/loop_reading.py (762 lines, must not grow)
        - memory/tests/test_switch_and_own_rows.py (247 lines)
        - memory/README.md
        - CHANGELOG.md
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - After recall goes off for the key of an unshown row, the id list does not hold that id. The saved block stays. This holds for a turn recall, a service hop, an in-process hop and a seeded subagent.
        - With no switch change, the sent bytes and the id list are equal to the old behavior. The same holds when only an unrelated key goes off.
        - The existing switch tests pass with no change to their assertions.
        - CHECK: `cd memory && wc -l memtrunk_memory/injection/ledger.py memtrunk_memory/injection/recall_injection.py memtrunk_memory/injection/loop_reading.py`
          EXPECT: at most 519, 1964 and 762.
        - CHECK: `cd memory && ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`
          EXPECT: exit 0.
        - CHECK: `cd memory && python -m mypy memtrunk_memory ../memtrunk_launcher`
          EXPECT: exit 0.
    - **Tests to Write:** one case for each write path of an id, each with a red control.
    - **Steps:**
        1. Write the failing tests.
        2. Add the per-id project record and the removal.
        3. Run the targeted tests, the red controls, ruff and mypy.
        4. Update the README section on recall switches and the changelog.

**Phase outcome**

- Phase 1 review: APPROVED, with two MINOR findings. Both are fixed in a second commit.
- Files outside the plan list: `memory/memtrunk_memory/injection/loop_context.py`, docstring only.
- A replaced id set passes later ids to the set that replaced it.
- Final review of the integrated diff: APPROVED. One MINOR finding about that link needs no fix.

**Open Issues**

None.
