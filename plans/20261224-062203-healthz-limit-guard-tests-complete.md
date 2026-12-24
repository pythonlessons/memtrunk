## Plan complete: pin the health status time limit and the in-flight guard

Two tests now pin the two claims of the issues. No production code changed.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/73
**Batch:** https://github.com/pythonlessons/memtrunk/issues/73, https://github.com/pythonlessons/memtrunk/issues/74
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/133
**Autonomy:** L3 (unattended policy `on`, CLAUDE.md:20)

**Phases completed:** 2 of 2

1. Split of the selection health test file. It is a pure move. Review: APPROVED.
2. Two tests for the time limit and the in-flight guard. Review: APPROVED.

The final review of the whole diff is also APPROVED. No member of the batch was dropped.

**Files changed:**

- `memory/tests/test_healthz_selection.py`
- `memory/tests/test_healthz_selection_status.py` (new)
- `memory/tests/healthz_selection_support.py` (new)
- `CHANGELOG.md`

**Test results:**

- The two test files pass 47 of 47 tests. Before the change, the old file passed 46 of 46.
- `ruff check`, `ruff format --check` and `mypy` pass.
- With the limit at `0.0` or `None`, or with no limit on the wait, the new test fails.
- Without the in-flight guard, the hung test fails on the new assert and not on `CancelledError`.
- The protected-path check exits 0.

Test gate: targeted (2 tests), full suite left to the MR pipeline

The chosen tests are `memory/tests/test_healthz_selection.py` and `memory/tests/test_healthz_selection_status.py`. The reason is that the diff changes test files in `memory/tests/`, the changelog and plan files.

**Assumptions:**

- "Too short for a provider that answers at once" means a limit under 0.1 s.
- A limit over 1 s counts as removed.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| The time limit test reads how the probe waits | debt | LOW | agent-ok | `memory/tests/test_healthz_selection_status.py:172` | `memory/tests/test_healthz_selection_status.py` | not filed: no work is due. The test fails loudly if the wait method changes. |

**Lessons:** none.
