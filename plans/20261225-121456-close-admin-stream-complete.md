## Plan Complete: Close the admin stream source when the client leaves

The admin stream response now closes its source and runs `release` inside the request. A new class, `ClosingStreamingResponse`, does this for both stream operations.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/199
**PR:** https://github.com/pythonlessons/memtrunk/pull/217
**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Phases completed:** 1 of 1. Risk: MEDIUM.

**Files created or changed**
- `memory/memtrunk_memory/closing_stream.py` (new)
- `memory/memtrunk_memory/app.py` (shrank from 616 to 611 lines)
- `memory/tests/test_admin_stream_close.py` (new, 11 tests)
- `memory/tests/test_package_self_contained.py` (the new module is on the web framework allowlist)
- `CHANGELOG.md`

**Behaviour**
- On the old code, a client that left during a paused send left the source suspended. A failed send under ASGI spec 2.4 also skipped `release`. The new tests show both.
- On the old code, a client that left while the source waited for data already closed the source under spec 2.3.
- A stream that ends normally gives the same bytes and headers.

**Reviews**
- Phase review: APPROVED.
- Final review of the whole diff: APPROVED.
- Follow-up review of the added unit test, the docstring and the changelog merge: APPROVED.

**Checks**

Test gate: targeted (7 tests), full suite left to the MR pipeline

- Chosen tests: `test_admin_stream_close.py`, `test_lifespan_spend_buffering.py`, `test_package_self_contained.py`, `test_recall_disconnect.py`, `test_reranker_background_push.py`, `test_service_app.py`, `test_summarizer_env.py`. The run also added `test_archive_export.py`.
- Result on the final merged tree: 3809 passed, 23 skipped. `ruff check` and `mypy` passed.
- Reason for the targeted gate: the project declares it.
- Earlier, the selector reported `closing_stream.py` as uncovered, because no test imported it. The run then used the full memory suite twice. Both runs passed (17334 passed, then 17344 passed, 553 skipped each).
- The run then added a unit test that imports the class. The selector covers the module since then.
- The embedder suite did not run locally. The change does not touch the embedder.

**Known limit**
- From ASGI spec 2.4, a source that waits for data stays open until it sends. The uvicorn version in the lock file declares spec 2.3.

**Lesson candidate (not saved, unattended run)**
- The test selector sees coverage through imports. A new module that tests reach only through the app counts as uncovered.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Admin stream does not see a client leave under ASGI spec 2.4 | debt | LOW | guarded | `memory/memtrunk_memory/closing_stream.py:31` | ghcp-dedupe-1da11421242b | https://github.com/pythonlessons/memtrunk/issues/218 |
| `ruff format --check` fails on one test file, also before this change | debt | LOW | guarded | `memory/tests/test_package_self_contained.py:816` | `memory/tests/test_package_self_contained.py` | not filed: ruff format is not a project gate |
