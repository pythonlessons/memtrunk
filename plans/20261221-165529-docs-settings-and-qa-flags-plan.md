## Plan: Document two memory settings and two qa_bench options

Two doc issues, one branch, one PR. Phase 1 adds `MEMORY_EMBEDDING_CACHE_PATH` and `consolidationLookahead` to `docs/self-hosting.md`. Phase 2 adds `--reuse` and `--embedding-cache` to the QA section of `docs/benchmarks.md`. Each phase adds one `CHANGELOG.md` entry. Every fact comes from the README files that the issues name.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/44
**Batch:** https://github.com/pythonlessons/memtrunk/issues/44, https://github.com/pythonlessons/memtrunk/issues/45
**Worktree:** /home/rokas/Projects/memtrunk/.claude/worktrees/docs-settings-and-qa-flags
**Branch:** docs/settings-and-qa-flags

**Autonomy:** L3 (unattended policy on, CLAUDE.md "Unattended policy")

Batch risk is LOW. Both issues carry `autonomy:agent-ok` and `risk:LOW`. No protected path changes. Test gate is `targeted`.

**Phases 2**

1. **Phase 1: Document the two memory settings (issue 44)**
    - **Objective:** `docs/self-hosting.md` names `MEMORY_EMBEDDING_CACHE_PATH` and `consolidationLookahead` with defaults and one sentence of purpose each, and links to `memory/README.md`.
    - **Risk:** LOW
    - **Files-touched:**
        - /home/rokas/Projects/memtrunk/.claude/worktrees/docs-settings-and-qa-flags/docs/self-hosting.md (163 lines)
        - /home/rokas/Projects/memtrunk/.claude/worktrees/docs-settings-and-qa-flags/CHANGELOG.md
    - **Parallel-safe:** yes (no file overlap with phase 2, but both edit `CHANGELOG.md`, so run in order)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The page names both settings, each with its default and one purpose sentence, in section 3 near the settings paragraph.
        - Each fact matches `memory/README.md` (lines 171 and 838) and `memory/.env.example` (line 43).
        - Every relative link that the change adds opens the right file or section.
        - CHECK: run `python -m pytest -q -p no:cacheprovider tests/test_docs_contents.py` in `memory/` with `MEMTRUNK_MEMORY_EXTENSIONS=off`. EXPECT: exit 0.
    - **Steps:**
        1. Read the two source passages and the settings place in section 3.
        2. Add a short entry for each setting. Copy facts only.
        3. Add one entry under `## [Unreleased]` in `CHANGELOG.md`.
        4. Run the CHECK command.

2. **Phase 2: Document the two qa_bench options (issue 45)**
    - **Objective:** The section "End-to-end QA with `qa_bench`" of `docs/benchmarks.md` describes `--reuse` (modes and default) and `--embedding-cache`, and links to `memtrunk_benchmarks/README.md`.
    - **Risk:** LOW
    - **Files-touched:**
        - /home/rokas/Projects/memtrunk/.claude/worktrees/docs-settings-and-qa-flags/docs/benchmarks.md (1127 lines, markdown, outside the file-size rule)
        - /home/rokas/Projects/memtrunk/.claude/worktrees/docs-settings-and-qa-flags/CHANGELOG.md
    - **Parallel-safe:** no (depends on phase 1 because both edit `CHANGELOG.md`)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The section describes `--reuse` with its modes and default, and `--embedding-cache` with its default.
        - Each fact matches `memtrunk_benchmarks/README.md` (lines 1207 and 1329 and the text near them).
        - No text between `results:begin` and `results:end` markers changes.
        - CHECK: run `git diff -U0 origin/develop -- docs/benchmarks.md` in the worktree and read the hunk headers. EXPECT: every hunk lies outside the marker blocks.
        - CHECK: run `python -m pytest -q -p no:cacheprovider tests/test_docs_contents.py tests/test_gate_default_numbers.py` in `memory/` with `MEMTRUNK_MEMORY_EXTENSIONS=off`. EXPECT: exit 0.
    - **Steps:**
        1. Read the README passages for both options.
        2. Add one short paragraph to the QA section. Copy facts only.
        3. Add one entry under `## [Unreleased]` in `CHANGELOG.md`.
        4. Run the CHECK commands.

**Risks/Followups**
- The repository has no link checker (`CONTRIBUTING.md:104`). Reviewers open each added link by hand.
