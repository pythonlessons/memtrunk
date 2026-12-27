## Plan Complete: Direct remember respects memory off

A direct remember write now refuses a user whose memory is off. It sends no text to the embedder and stores no row. A Deep memory forbid alone does not refuse the write. With auth off, nothing changes.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/290
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/292

**Phases Completed:** 1 of 1
1. Phase 1: Refuse a direct remember of a user with memory off. The phase review ended APPROVED.

The final whole-task review ended APPROVED with two MINOR findings. The run fixed them. A check of that fix found one stale reason string, which the run also fixed. A last check ended APPROVED.

**All Files Created/Modified:**
- `memory/memtrunk_memory/ingestion/direct_ingest.py`
- `memory/tests/test_direct_write_switch.py`
- `memory/tests/test_model_send_census.py`
- `memory/README.md`
- `docs/upgrading.md`
- `CHANGELOG.md`
- The plan file and this report, in the `plans` folder.

**Key Functions/Classes Added:**
- `_check_memory_on`, which `_remember` calls before every other step.

**Evidence for the Fixed entry:**
- On `origin/develop`, `_check_inject_consent` reads only the project switch. `_remember` then calls `embed_documents_off_loop`. No memory read exists on that path.
- The new tests on the old source gave 16 failed and 34 passed.

**Test Coverage:**
- New tests: each memory-off state with and without a project, a Deep memory forbid, auth off, a failed read, `remember_durable_memory` and a user with no mirror row.
- Run in `memory/` with `MEMTRUNK_MEMORY_EXTENSIONS=off`: `python -m pytest -p no:cacheprovider -q -n 2` on the capture dedupe, derived row scrub, direct ingest, direct write switch, send census, row copy census and switch of one user test files. 250 passed, 3 skipped (they need a live PostgreSQL), exit 0.
- Run in `memory/`: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`, exit 0. `python -m mypy memtrunk_memory ../memtrunk_launcher`, no issues, exit 0.
- Run in `embedder/`: `python -m pytest -p no:cacheprovider -q tests/test_public_surface_hygiene.py`: 31 passed, exit 0.
- Left to CI: the full `memory` and `embedder` suites and the PostgreSQL job.

Test gate: targeted (7 tests), full suite left to the MR pipeline

The selector chose these files, because they cover the changed source and test files:
- `memory/tests/test_capture_cross_path_dedupe.py`
- `memory/tests/test_capture_cross_path_dedupe_pg.py`
- `memory/tests/test_derived_row_scrub.py`
- `memory/tests/test_direct_ingest_shape_scrub.py`
- `memory/tests/test_direct_write_switch.py`
- `memory/tests/test_model_send_census.py`
- `memory/tests/test_switch_of_one_user.py`

The plan check also ran `memory/tests/test_row_copy_census.py`.

Revision cycles: 0

Reflection rows written: 0

**Lesson candidate (not written to the lessons file):** Recall and the background jobs use different "off" terms. Recall needs the memory grant. The jobs and the direct remember path use `hard_off_exists`.

**Skill candidate:** none.

**Follow-ups:**

**For the owner:**
- A host application may expect an explicit remember to stay allowed while memory is off (`memory/memtrunk_memory/ingestion/direct_ingest.py:303`). A reviewer recalled this and did not verify it. Recommendation: keep the refusal, because the issue asks the code to enforce the switch.

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Keep a direct capture from storing turns for a user with memory off | bug | MEDIUM | guarded | `memory/memtrunk_memory/ingestion/direct_ingest.py:205` | ghcp-dedupe-4d5d4d19f777 | https://github.com/pythonlessons/memtrunk/issues/293 |
| A switch that goes off after the read does not stop the write | bug | LOW | guarded | `memory/memtrunk_memory/ingestion/direct_ingest.py:303` | `memory/memtrunk_memory/ingestion/direct_ingest.py` | not filed: low risk |
| With auth on, capture and remember treat a user with no mirror row differently | debt | LOW | guarded | `memory/memtrunk_memory/ingestion/direct_ingest.py:195` | `memory/memtrunk_memory/ingestion/direct_ingest.py` | not filed: low risk |
| No test sends the new refusal through the three route handlers | debt | LOW | agent-ok | `memory/memtrunk_memory/app.py:446` | `memory/memtrunk_memory/app.py` | not filed: low risk |
| A host application may expect an explicit remember with memory off | decision | LOW | owner | `memory/memtrunk_memory/ingestion/direct_ingest.py:303` | `memory/memtrunk_memory/ingestion/direct_ingest.py` | not filed: low risk |
| A README bullet about status 400 named no condition | doc | LOW | agent-ok | `memory/README.md:947` | `memory/README.md` | fixed in this run |
| The send census did not record the memory read of `_remember` | debt | LOW | agent-ok | `memory/tests/test_model_send_census.py:187` | `memory/tests/test_model_send_census.py` | fixed in this run |
| The reason of the live send class named remember | debt | LOW | agent-ok | `memory/tests/test_model_send_census.py:116` | `memory/tests/test_model_send_census.py` | fixed in this run |

**Stays on the machine:** nothing on purpose. The run removes its task worktree after the merge.
