## Plan: Keep waiting turns in place when a project is deleted

The public project deletes of the package can delete the turn that gives a later turn its project. The later turn can then move to an older project. The fix makes both project deletes claim the waiting turns first, in the same transaction.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/259
**Worktree:** .claude/worktrees/delete-project-waiting-turns
**Branch:** fix/delete-project-waiting-turns

**Autonomy:** L3 (unattended policy on, CLAUDE.md:25)

**Assumptions:**
- PR 260 already repaired `remove_session_memory`. This plan does not change its behavior.
- The function `capture_inbox_delete_by_project` has the same gap when a host calls it first. It is part of the same finding, so the fix covers it.
- A later owner comment on the issue asks for three small text points. The plan includes them.

**Phases (1)**
1. **Phase 1: Claim waiting turns before a project delete**
    - **Objective:** A public project delete does not move a turn with no project to an older project.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `memory/memtrunk_memory/_facade/erasure.py` (112 lines)
        - `memory/tests/test_erase_of_loose_turns.py` (393 lines)
        - `memory/memtrunk_memory/shared/platform/engine.py` (362 lines, docstring only)
        - `memory/README.md` (Markdown, exempt from the size limit)
        - `CHANGELOG.md` (Markdown, exempt from the size limit)
        - the old completion report of the erase test connection change (one wrong statement)
    - **Parallel-safe:** yes (one phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - `session_memory_delete_by_project` and `capture_inbox_delete_by_project` of the public API keep their names and signatures. Each takes the erase lock, then claims the waiting turns, then deletes, in one transaction.
        - A test calls the public deletes on a session with turns of two projects and a later turn with no project. No digest of the older project reads that turn. The test covers both call orders and a turn that is only captured.
        - A failed delete leaves no written project behind, also when the caller commits.
        - The new test fails without the change.
        - The module docstring, the two function docstrings and `memory/README.md` state the erase lock and the deadlock retry rule correctly.
        - The `memory/README.md` host rules name the rule that the engine gives each session its own connection. The `engine.py` docstring limits the shared connection to `:memory:`. The old completion report names one test with four cases.
    - **Tests to Write:** a parametrized public project delete test, an erase lock order check and a rollback check.
    - **Steps:**
        1. Write the failing test.
        2. Change the two public deletes.
        3. Update the docs and the changelog.
        4. Run the targeted tests, the red controls and the lint gates.

**Risks/Followups**
- `session_memory_delete_by_project` with `project=None` breaks the type hint. By reading, it can delete each row with no project (`memory/memtrunk_memory/repositories/session_memory.py:2763`). Nobody ran it.
- A host that calls `delete_memory_labels_for_project` before the delete keeps the labels of the claimed rows (`memory/memtrunk_memory/repositories/label_stat.py:105`). They hold no turn text.

## Phase outcomes

- Phase 1: APPROVED by the phase review. Files: `erasure.py`, the loose turn erase test, `engine.py`, `memory/README.md`, `CHANGELOG.md`, one old report.
- Three minor documentation findings. This run fixes them.
- Final review: APPROVED, with two wording findings. This run fixes them. A reviewer checked the fix and approved it.
