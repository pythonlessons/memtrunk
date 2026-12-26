## Plan: Run the tracked-file guard before each push

Add one written rule to `CLAUDE.md` "Run and test". The rule makes a run start the guard before each push. The guard then checks new plan and report files.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/162
**Worktree:** `.claude/worktrees/guard-before-push`
**Branch:** `docs/guard-before-push`

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Assumptions**
- The test selector is in the shared framework. This repository does not own it, so this run does not change it.
- The selector skips plan, report and doc files. It selects no test for them.
- A written rule is the smallest fix. A tracked `pre-push` hook needs a git setting in each clone, and this run cannot set it.
- `CLAUDE.md` is a protected path. This run opens a pull request and does not merge it.

**Phases**
1. **Phase 1: Add the rule and the changelog entry**
    - **Objective:** A run that reads `CLAUDE.md` starts the guard before each push, after it adds new files to git.
    - **Risk:** LOW
    - **Files-touched:**
      `CLAUDE.md`
      `CHANGELOG.md`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - "Run and test" in `CLAUDE.md` gives the guard command, its folder and the time to run it (before each push).
        - The rule says to add new files to git first, because the guard reads only tracked files.
        - The rule says that the test selection does not choose the guard.
        - CHECK: run the documented command in `embedder/`. EXPECT: exit 0.
        - CHECK: add a new plan file with a planted home path to git, then run the same command. EXPECT: a failure that names that file. Then remove the file and its index entry.
        - No `Merge policy:`, `Unattended ...`, `Test gate:`, `CI/CD:` line changes.
        - `CHANGELOG.md` has one new entry under `## [Unreleased]`.
    - **Tests to Write:** none. The change is text only. The planted file above is the red control.
    - **Steps:**
        1. Add the rule to "Run and test" in `CLAUDE.md`.
        2. Add the entry to `CHANGELOG.md`.
        3. Run the two checks.

**Risks/Followups**
- Nothing enforces a written rule. A person who does not read `CLAUDE.md` still sees the fault first in CI.
