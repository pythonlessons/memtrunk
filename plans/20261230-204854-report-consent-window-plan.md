## Plan: Respect the current consent period

**Autonomy:** L3 (approved on 2026-12-30)
**Worktree:** Separate task checkout
**Branch:** `fix/report-consent-window`

### Phase 1: Apply the report worker's consent boundary to backfill

**Objective:** After withdrawal, a new opt-in must never authorize the processing of reports from a previous consent period.
**Risk:** HIGH
**Parallel-safe:** No. Reproduce the problem before the fix.
**Leaves system working:** YES

**Files-touched:**
- `memory/memtrunk_memory/ingestion/subagent_turn_facts_backfill.py` (374 lines)
- `memory/memtrunk_memory/repositories/agent_report.py` (466 lines, only if necessary)
- `memory/tests/test_subagent_turn_facts_backfill_consent.py` (new)
- `CHANGELOG.md` (753 lines of Markdown)

**Acceptance criteria:**
- Use synthetic data to show the failure before the fix.
- Match the report worker before, at and after the consent boundary. Check both turn timestamps.
- Reject old reports and new reports with old source turns. Make no model calls for these runs.
- Test withdrawal and re-enrollment. Keep eligible runs moving in mixed batches.
- Preserve stored data. Avoid unnecessary database queries.
- Check package isolation and public content. Require independent review before a local commit.

**Steps:**
1. Compare the worker and backfill on the same revision.
2. Add regression tests for the consent boundary, re-enrollment and mixed batches.
3. Run the tests on the original code. Apply the smallest correction and repeat the tests.
4. Check the regression tests with negative controls. Run the targeted checks and review the diff.
