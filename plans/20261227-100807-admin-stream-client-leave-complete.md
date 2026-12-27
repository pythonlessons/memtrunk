## Plan Complete: End the admin stream when the client leaves (ASGI 2.4)

From ASGI spec 2.4, the admin stream now ends and closes its source when the client leaves. A failed send logs no server error. The archive export also shields its database read.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/218
**PR:** https://github.com/pythonlessons/memtrunk/pull/283
**Autonomy:** L3 (unattended policy on, CLAUDE.md:25)

**Phases Completed:** 1 of 1. Risk: MEDIUM.

**All Files Created/Modified:**
- `memory/memtrunk_memory/closing_stream.py`
- `memory/memtrunk_memory/admin/archive_export.py`
- `memory/tests/test_admin_stream_close.py`
- `memory/tests/test_admin_stream_export_leave.py` (new)
- `CHANGELOG.md`

**Behaviour**
- From spec 2.4, the response asks Starlette to listen for the disconnect.
- Below spec 2.4, the stream response takes the same path as before.
- A client that leaves during an export read now waits for that read to end.
- `app.py` and the telemetry middleware did not change.

**Reviews**
- Phase review: NEEDS_REVISION. The new cancel could leave a database connection checked out in the archive export.
- Re-review after the fix: APPROVED.
- Final review of the whole diff: APPROVED.
- Check of the two later wording fixes: APPROVED.

**Checks**

Test gate: targeted (4 tests), full suite left to the MR pipeline

- The selector chose `test_admin_stream_close.py`, `test_admin_stream_export_leave.py`, `test_archive_export.py` and `test_stored_place_visibility.py`.
- Reason for the targeted gate: the project declares it.
- Run in `memory/` on the merged tree: the four chosen files, 76 passed, exit 0.
- An earlier run on the merged tree added `test_recall_disconnect.py`, `test_package_self_contained.py` and `test_benchmark_gate_run.py`: 4083 passed, 23 skipped, exit 0.
- `ruff check` and `mypy`: exit 0.
- `tests/test_public_surface_hygiene.py` in `embedder/`: 31 passed, exit 0.
- Left to CI: the full memory and embedder suites.

**Fixed entries, evidence on the integration branch**
- Stream: `origin/develop:memory/memtrunk_memory/closing_stream.py:16` to `:18` states that from spec 2.4 the source stays open until it sends. The new stream tests failed on that source.
- Export: `origin/develop:memory/memtrunk_memory/admin/archive_export.py:111` opens the session with no shield. The new export test failed on that code, also under spec 2.3.

**Limits**
- No server with ASGI spec 2.4 ran against this change. The tests force the scope.
- The export connection fault is shown on SQLite. A review probe also saw pool errors on PostgreSQL.

Revision cycles: 1

Reflection rows written: 1

**Lesson candidate (not saved, unattended run)**
- A change that lets a server cancel a stream source must check each await of that source. An unshielded database session can then leak its connection.

**Skill candidate**
- none

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| The export leaks a connection when the new cancel reaches it | bug | MEDIUM | guarded | `memory/memtrunk_memory/admin/archive_export.py:111` | `memory/memtrunk_memory/admin/archive_export.py` | fixed in this run |
| The embedder log stream uses a plain stream response | debt | LOW | guarded | `embedder/embedder_service/app.py:450` | `embedder/embedder_service/app.py` | not filed: low risk |
| A client that leaves during an upload is logged with status 500 | debt | LOW | guarded | `memory/memtrunk_memory/app.py:488` | `memory/memtrunk_memory/app.py` | not filed: low risk |
| A leave waits for the current export read, and SQLite does not cap that time | debt | LOW | guarded | `memory/memtrunk_memory/admin/archive_export.py:111` | `memory/memtrunk_memory/admin/archive_export.py` | not filed: low risk |
| The stream fix depends on the Starlette path for specs below 2.4 | debt | LOW | guarded | `memory/memtrunk_memory/closing_stream.py:12` | `memory/memtrunk_memory/closing_stream.py` | not filed: low risk |
| Framework gap: reviewer-rejection in skills/implementation-workflow/PROOF.md | debt | LOW | guarded | `skills/implementation-workflow/PROOF.md:1` | `skills/implementation-workflow/PROOF.md` | not filed: low risk |
| Wording of a changelog entry and a plan line | doc | LOW | agent-ok | `CHANGELOG.md:109` | `CHANGELOG.md` | fixed in this run |
