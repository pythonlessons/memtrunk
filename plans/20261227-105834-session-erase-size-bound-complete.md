## Plan Complete: Measure the session erase at 500,000 rows

**Plan:** `20261227-105834-session-erase-size-bound-plan.md`
**Branch:** fix/session-erase-size-bound
**Issue:** https://github.com/pythonlessons/memtrunk/issues/193
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/281

The bound of one session erase stays at 100,000 memory rows. The run measured an erase of 500,000 rows on PostgreSQL 16 and SQLite. The pull request records the result and changes no behavior.

The issue stays open. The owner must accept the bound or choose another one.

**Phases Completed:** 1 of 1
1. Phase 1: Measure and set the bound

**All Files Created/Modified:**
- `CHANGELOG.md`
- `memory/README.md`
- `memory/memtrunk_memory/repositories/session_lineage.py` (comment only)
- `memory/tests/test_session_erase_limits.py` (comment only)
- the plan and this report in `plans/`

**Measured runs**

The data shape for 500,000 rows had 50,000 relations, 25,000 restated rows and 250,000 entity mentions. The rows had short texts and no vectors. The test machine was busy. Each setup ran once.

| Database | Rows | Statement limit | Result | Transaction | Statements | Longest | Over 2.5 s |
|---|---|---|---|---|---|---|---|
| PostgreSQL 16 (control) | 100,000 | 5 s | success | 8.5 s | 320 | 0.83 s | 0 |
| PostgreSQL 16 | 500,000 | 5 s | success | 121.4 s | 1454 | 3.28 s | 2 |
| PostgreSQL 16 | 500,000 | none | success | 136.3 s | 1448 | 4.66 s | 3 |
| SQLite, file on a RAM disk | 500,000 | none set | success | 32.8 s | 1439 | 0.82 s | 0 |

- The longest PostgreSQL statement is the select of restated rows in `restatement.hand_over`.
- The harness called the real `admin.sessions.erase_sessions`. It checked the deleted rows and the kept rows.
- The harness is not in the repository.
- The earlier record at 100,000 rows says 31 s and 1.1 s. The control was faster. The host load was lower, but nobody proved the cause.
- The phase reviewer repeated the 100,000 control on PostgreSQL: 7.48 s, longest 0.61 s. The reviewer did not repeat the 500,000 runs.
- The reviewer also ran a 50 ms limit at 100,000 rows. The erase failed and changed no row.

**Decision under the rule**

The rule was fixed before the measurement. The bound goes to 500,000 only if each PostgreSQL statement takes 2.5 s at most. Some statements took more, so the bound stays.

**Assumptions**
- The issue says 200,000 rows. The bound on `develop` was already 100,000 rows.
- The triage comment recommended to keep the bound when the larger erase is not safe. It named the old bound of 200,000. So the run does not treat it as an acceptance of 100,000.

**Test Coverage:**
- Total tests written: 0, because no behavior changed.
- Run in `memory/`: `python -m pytest -q tests/test_session_erase_limits.py tests/test_session_erasure_lineage.py` with `MEMTRUNK_MEMORY_EXTENSIONS=off`: 57 passed, exit 0.
- Run in `memory/`: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`: exit 0.
- Run in `memory/`: `python -m mypy memtrunk_memory ../memtrunk_launcher`: no issues, exit 0.
- Run in `embedder/`: `python -m pytest -q tests/test_public_surface_hygiene.py`: 31 passed, exit 0.
- Left to CI: the full `memory/` and `embedder/` suites in `.github/workflows/ci.yml`.

Test gate: targeted (1 tests), full suite left to the MR pipeline

The selector chose `memory/tests/test_session_erase_limits.py`, because the diff changes that file. The run also ran the lineage tests as a `CHECK:` gate.

**Reviews:** the phase review and the final review said APPROVED. Each had one minor wording finding, and both are fixed.

Revision cycles: 0

Reflection rows written: 0

**Lesson candidates:** none. **Skill candidates:** none.

**Follow-ups:**

**For the owner:**
- Accept the session erase bound of 100,000 rows, or choose another one (`memory/memtrunk_memory/repositories/session_lineage.py:19`). Recommendation: accept 100,000, because a larger session is not realistic today.

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Accept the session erase bound of 100,000 rows | decision | LOW | owner | `memory/memtrunk_memory/repositories/session_lineage.py:19` | ghcp-dedupe-68ee711fadb4 | https://github.com/pythonlessons/memtrunk/issues/193 |
| Make the restated-row statements of a large erase faster | debt | LOW | guarded | `memory/memtrunk_memory/repositories/restatement.py:1` | `memory/memtrunk_memory/repositories/restatement.py` | not filed: low risk |
