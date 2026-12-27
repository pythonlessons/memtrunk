## Plan: Measure the session erase at 500,000 rows

**Issue:** https://github.com/pythonlessons/memtrunk/issues/193
**Worktree:** .claude/worktrees/session-erase-size-bound
**Branch:** fix/session-erase-size-bound
**Autonomy:** L3 (unattended policy on, CLAUDE.md:25)

Measure one session erase of 500,000 memory rows with the queries on `develop`. Use PostgreSQL 16 and SQLite. Raise the bound only when the measurement proves it. Otherwise keep the bound and record the result.

The issue text says that the bound is 200,000 rows. The bound on `develop` is 100,000 rows (`memory/memtrunk_memory/repositories/session_lineage.py:19`). The later entity cleanup work lowered it, because one statement took up to 4.7 s of the 5 s limit at 200,000 rows.

**Assumptions**
- The run takes the recommended default of the triage comment on the issue. It raises the bound only if the erase stays safely within the statement limit. Otherwise it keeps the current bound.
- "Safely" means this rule, fixed before the measurement. Every statement of every PostgreSQL run at 500,000 rows takes 2.5 s at most, which is half of the limit. The SQLite erase also succeeds. Then the bound is 500,000. In every other case the bound stays at 100,000.
- The run does not change the erase queries. The issue scope is the size bound only.

**Phases (1)**

1. **Phase 1: Measure and set the bound**
    - **Objective:** Measure the erase of 500,000 rows on PostgreSQL 16 and SQLite. Set the bound by the rule above.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `memory/memtrunk_memory/repositories/session_lineage.py` (comment, and the bound only when the rule allows it)
        - `memory/README.md` (the "Limits" list of the restated-facts section, 1827 lines, Markdown is exempt from the size limit)
        - `CHANGELOG.md` (`[Unreleased]`)
        - `memory/tests/test_session_erase_limits.py` (the bound only when it changes, and one stale comment, 332 lines)
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The 500,000-row erase has a measured result on PostgreSQL 16 and on SQLite, with the queries of this branch.
        - The PostgreSQL result states whether the erase succeeds with the default 5 s limit. It also states the longest statement and the transaction time with no limit.
        - A 100,000-row control run with the same harness is recorded.
        - The data shape is 5 times the shape of the earlier 100,000-row measurement: 50,000 relations, 25,000 restated rows and 250,000 entity mentions.
        - The bound follows the rule above.
        - CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_session_erase_limits.py tests/test_session_erasure_lineage.py` in `memory/`. EXPECT: exit 0.
        - CHECK: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` in `memory/`. EXPECT: exit 0.
        - CHECK: `python -m mypy memtrunk_memory ../memtrunk_launcher` in `memory/`. EXPECT: exit 0.
        - CHECK: `python -m pytest -q tests/test_public_surface_hygiene.py` in `embedder/`, with new files added to git. EXPECT: exit 0.
    - **Tests to Write:** none when the bound stays. When the bound changes, the bound test takes the new value.
    - **Testing approach:** implementation-first (measure, then verify).

**Phase 1 outcome**
- Verdict: APPROVED, with one minor wording finding in `memory/README.md`. It is fixed.
- Result: the bound stays at 100,000. At 500,000 rows the erase succeeded, but some PostgreSQL statements took more than 2.5 s.
- Files: `memory/README.md`, `memory/memtrunk_memory/repositories/session_lineage.py`, `memory/tests/test_session_erase_limits.py`, `CHANGELOG.md`.
- Open: the acceptance of the kept bound belongs to the owner. The bound changed from 200,000 to 100,000 after the triage recommendation. So the pull request has no `Closes` line.

**Risks/Followups**
- The criterion "the owner accepts it" belongs to the owner. When the bound stays, the run records the recommended default that it applied.
- A large erase holds the erase lock of the user for its whole time. With the default statement timeout, another delete of that user waits 30 s at most. The report states the measured transaction time.
