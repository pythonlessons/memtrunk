## Plan: Keep the waiting turns of a user with memory off after a principal delete

**Issue:** https://github.com/pythonlessons/memtrunk/issues/291
**Autonomy:** L3 (unattended policy on, CLAUDE.md `Unattended policy:` line)
**Worktree:** `.claude/worktrees/principal-delete-memory-off`
**Branch:** fix/principal-delete-memory-off

A delete or a prune of the principal mirror will keep a closed row for a user whose memory is off. The existing memory-off predicates then hold the turns as before. The change needs no migration and erases no captured data.

**Context and analysis**
- `delete_principal` and `prune_orphans` in `repositories/principals.py` erase provider rows and recall query text. They then delete the mirror rows. The captured turns stay.
- A user with no principal row does not count as off. So the held turns become eligible again.
- The same gap opens the re-embed, the chunk backfill and the duplicate sweep for the stored rows of that user.
- The send gate reads the database again before each request. A kept row also stops a batch that was selected before the delete.

**Assumptions**
- The owner triage comment recommends this direction: the turns stay stored and reach no embedder. The run takes it.
- "Memory off" keeps the meaning of the enrichment selection: org off, org inactive, user disabled, admin off or self off.
- With auth off, the delete behaves as before, because the off predicates are not read.
- A later `PUT` of the principal with memory on releases the turns. That matches a switch-on of a live user.
- A user with memory on at the delete time gets the old hard delete.
- Users that were deleted before this change have no row. This change does not repair them.

**Phases: 1**

1. **Phase 1: Keep a closed principal row at delete and prune**
   - **Objective:** after a delete or a prune, the turns of an off user reach no embedder.
   - **Risk:** MEDIUM. The change is small, fails closed, and has no schema change and no API shape change.
   - **Files-touched:**
     - `memory/memtrunk_memory/repositories/principal_tombstone.py` (new)
     - `memory/memtrunk_memory/repositories/principals.py` (669 lines, must not grow)
     - `memory/tests/test_principal_delete_memory_off.py` (new)
     - `memory/README.md`
     - `CHANGELOG.md`
   - **Parallel-safe:** yes (one phase).
   - **Leaves system working:** YES.
   - **Acceptance criteria:**
     - A test shows that the waiting turns of an off user stay unsent after `delete_principal` and after `prune_orphans`.
       - CHECK: in `memory/`, `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_principal_delete_memory_off.py`
       - EXPECT: exit 0.
     - The same test fails when the new keep-row step is removed.
     - A delete of a user with memory on, or with auth off, removes the row as before.
     - No read API shows the kept row as a live principal. A second delete and a second prune do not count it again.
     - The documentation states what stays after a delete.

**Risks and follow-ups**
- A delete or prune of a user with memory on also removes the per-project opt-outs. Opted-out turns then become eligible. This is outside the issue.
- A delete that commits between the gate read and the request still loses. A switch-off has the same window.
- The kept row holds the user id. The captured turns already hold it.

**Phase 1 outcome:** APPROVED, 0 revision cycles. The kept row lives in `repositories/principal_tombstone.py`. `session_memory_archive.py` also changed, one read filter. Open: three minor review findings (a PostgreSQL race between a delete and a switch push, no test for a second prune batch, one README sentence). All three get a small fix after the sync.

**Final outcome:** the final review APPROVED. The row lock, a second-batch prune test and two text fixes followed the phase review. `test_principal_delete_memory_off_pg.py` is one more file than planned. Pull request: https://github.com/pythonlessons/memtrunk/pull/294. Follow-ups: issues 295 and 296.
