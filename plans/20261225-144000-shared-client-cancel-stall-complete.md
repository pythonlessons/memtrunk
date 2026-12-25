## Plan Complete: Cancelled answers and the shared HTTP client

The stall is real. Cancelled calls over HTTP/2 blocked a later call on the shared client. The shared client now uses HTTP/1.1 with connection limits.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/138
**MR/PR:** https://github.com/pythonlessons/memtrunk/pull/219

**Phases Completed:** 1 of 1
1. ✅ Phase 1: Reproduce the stall and fix the shared client

**Result on the old client:**
- `test_a_later_call_works_after_abandoned_answers[_cancel_the_task]` failed with `httpx.ReadTimeout`. The other 2 tests passed.
- A scratch script showed that the connection window reached 0 bytes after the cancels.
- The read timeout case did not stall, on the old client or the new one.

**All Files Created/Modified:**
- `memory/memtrunk_memory/shared/platform/http.py`
- `memory/tests/test_shared_client_cancel.py`
- `CHANGELOG.md`

**Reviews:**
- The phase review ended APPROVED. It ran the test on the old client and saw the failure.
- The final review of the integrated diff ended APPROVED.

**Test Coverage:**
- Total tests written: 3
- The new test and the related client tests pass on the merged tree. `ruff` and `mypy` pass.

Test gate: targeted (1 tests), full suite left to the MR pipeline
- Chosen test: `memory/tests/test_shared_client_cancel.py`.
- Reason: the selection tool found this test for the diff. The project declares `Test gate: targeted`.

**Assumptions:**
- The connection limit is 100, the idle connection limit is 20 and the idle expiry is 5 s. These are the httpx defaults.

**Known limit:**
- More than 100 concurrent calls to one TLS endpoint now wait for a free connection, up to the pool timeout. The default settings stay far below this number.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Stale http2 comment in the memory package dependency list | doc | LOW | guarded | memory/pyproject.toml:15 | ghcp-dedupe-9459c9b99d80 | https://github.com/pythonlessons/memtrunk/issues/220 |
