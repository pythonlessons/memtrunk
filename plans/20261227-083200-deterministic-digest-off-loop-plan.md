## Plan: Run the deterministic digest off the event loop

`ExtractiveSummarizer` does all its CPU work on the event loop. The plan moves it to its own module. Then it runs the whole computation in a worker thread.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/279
**Worktree:** `.claude/worktrees/deterministic-digest-off-loop` (under the repository root)
**Branch:** fix/deterministic-digest-off-loop

**Autonomy:** L3 (unattended policy `on`, `CLAUDE.md` `Unattended policy:` line)

**Gates:** `Merge policy: auto`, `Test gate: targeted`, `Changelog: file`. Issue risk MEDIUM, autonomy guarded.

**Assumptions**
- The output of the digest does not change.
- `summarize_session` moves off the loop too, because `digest_session` and the synthesis path both use it.

**Phases**
1. **Phase 1: Move the deterministic summarizer to its own module**
    - **Objective:** A pure move in its own commit. `summarizer.py` (1919 lines) gets shorter.
    - **Risk:** LOW
    - **Files-touched:**
        - `memory/memtrunk_memory/ingestion/summarizer.py`
        - `memory/memtrunk_memory/ingestion/extractive_summarizer.py` (new)
        - a test file, only when it reads the moved source text
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The moved code does not change.
        - `summarizer.ExtractiveSummarizer` and the other names that callers and tests use still resolve.
        - The targeted tests, ruff and mypy pass.
2. **Phase 2: Run the digest in a worker thread**
    - **Objective:** `digest_session` and `summarize_session` do not block the event loop.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `memory/memtrunk_memory/ingestion/extractive_summarizer.py`
        - `memory/tests/test_extractive_summarizer_off_loop.py` (new)
        - `CHANGELOG.md`
    - **Parallel-safe:** no, it depends on phase 1
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The whole computation runs off the event loop: scrub, sentence scoring, concept count and entity extraction.
        - A test fails when a part of the computation runs on the loop. Each part has its own red control.
        - The digest output equals the output before the change.
        - The report holds the measured loop lag for a large backlog, before and after.
    - **Tests to Write:** loop answers during each part of `digest_session` and `summarize_session`.

**Risks/Followups**
- A worker thread shares the GIL. One long regex call on a large text can still stall the loop. Phase 2 measures it.
- The file size rule asks for a pure move in a separate PR. This run has one PR, so the move is a separate commit.

**Phase outcomes**
- Phase 1: APPROVED. Commit `427e0a6`. `summarizer.py` went from 1919 to 1780 lines. `effective_summary_max_chars` moved too, to avoid an import cycle. Then the branch merged `origin/develop` (PR 277).
- Phase 2: APPROVED. The computation of both methods runs in `asyncio.to_thread`. The summary budget is read on the loop, because the knob memo is not thread safe. Open: one long regex call on a very large turn can still hold the loop.
