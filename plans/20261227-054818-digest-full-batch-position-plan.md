## Plan: Move the read position past a full digest batch

In the periodic worker, a full batch keeps the start position of the call. A batch that no stage consumes then holds the position for ever. The fix stores the last digest of the batch as the position.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/242
**Worktree:** `.claude/worktrees/digest-full-batch-position`
**Branch:** fix/digest-full-batch-position

**Autonomy:** L3 (unattended policy `on`, CLAUDE.md:25)

**Assumptions**
- The position moves to the last digest that the full batch holds. The next call reads the digests that did not fit.
- A digest that a stage skips in a full batch waits until the read comes back to the oldest digest. Before, the next tick read it again.
- The design needs no new module state. A check for a repeated batch needs more state for the same result.
- A run without the periodic worker does not change.

**Phases (1)**
1. **Phase 1: Store the last digest of a full batch as the position**
    - **Objective:** A full batch that stays unconsumed does not stop the read of the digests behind the position.
    - **Risk:** LOW
    - **Files-touched:**
        - `memory/memtrunk_memory/ingestion/mining_spend.py` (164 lines)
        - `memory/tests/test_held_digest_mining.py` (240 lines)
        - `CHANGELOG.md`
        - `memory/README.md` (added after the phase review)
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - With both mining stages stubbed, a full batch stays unconsumed. A digest behind the position gets into a batch after its switch opens.
        - The digests that did not fit in a full batch are in the next call.
        - The docstring of `minable_digests` states the new rule.
        - `CHANGELOG.md` has a `Fixed` entry under `[Unreleased]`.
        - CHECK: in `memory/`, `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_held_digest_mining.py tests/test_mining_spend.py` with the worktree venv. EXPECT: exit 0.
    - **Tests to Write:**
        - A new test for the unconsumed full batch. It fails on the old line.
        - The test `test_a_full_batch_keeps_the_start_position` changes to the new rule. It fails when the position is the end of the last page.
    - **Steps:** test first, then the one-line change, then the docstring and the changelog, then lint and types.

**Risks/Followups**
- A run without the periodic worker reads the oldest digests first on each call. An unconsumed full batch blocks newer digests there. The issue does not cover this path (`memory/memtrunk_memory/ingestion/mining_spend.py:87`).

**Phase 1 outcome:** APPROVED. The reviewer ran the targeted tests and four red controls. Two MINOR text gaps are fixed after the review. No open issue.
