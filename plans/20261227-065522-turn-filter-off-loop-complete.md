## Plan Complete: Run the subagent turn filter off the event loop

The subagent turn facts stage now runs the turn filter and the window split in a worker thread. Both stop at the last window that the stage keeps. The scrub does not change.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/275
**PR:** https://github.com/pythonlessons/memtrunk/pull/278

**Phases Completed:** 1 of 1
1. Phase 1: move the filter, take it off the loop and make the stall tests able to fail. The phase review and the final review ended APPROVED.

**All Files Created/Modified:**
- `memory/memtrunk_memory/ingestion/subagent_turn_windows.py` (new)
- `memory/memtrunk_memory/ingestion/subagent_turn_facts.py`
- `memory/tests/test_subagent_turn_filter.py` (new)
- `memory/tests/test_subagent_turn_facts.py`
- `memory/tests/test_derived_stage_scrub.py`
- `CHANGELOG.md`

**Key Functions/Classes Added:**
- `first_windows`

**Evidence for the Fixed entry**
- `git show origin/develop:memory/memtrunk_memory/ingestion/subagent_turn_facts.py` calls `assistant_text_turns(rows)` directly at line 529. It splits at line 532. It has no `to_thread` call.
- The longest heartbeat gap of that direct call was 65.53 s on one host. The plan file holds the table.

**Test Coverage:**
- New tests cover the off-loop call, the scrub bound, the window equivalence, the filter CPU time and the dropped session.
- Run, in `memory/`: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q -n 2` on the seven selected files: 365 passed, 3 skipped, exit 0.
- Run, in `embedder/`: `python -m pytest -p no:cacheprovider -q tests/test_public_surface_hygiene.py`: 31 passed, exit 0.
- Run, in `memory/`: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`, exit 0.
- Run, in `memory/`: `python -m mypy memtrunk_memory ../memtrunk_launcher`, no issues in 348 source files, exit 0.
- Left to CI: the full `memory/` and `embedder/` suites, the Postgres tests and Python 3.12.

Test gate: targeted (7 tests), full suite left to the MR pipeline

Reason: `CLAUDE.md` declares `Test gate: targeted` and a CI pipeline. The selector chose these files:
- `memory/tests/test_derived_stage_scrub.py`
- `memory/tests/test_erase_during_model_call.py`
- `memory/tests/test_erase_of_a_shown_fact.py`
- `memory/tests/test_failed_digest_spend.py`
- `memory/tests/test_subagent_turn_facts.py`
- `memory/tests/test_subagent_turn_facts_pg.py`
- `memory/tests/test_subagent_turn_filter.py`

Revision cycles: 0

Reflection rows written: 0

**Lesson and skill candidates:** none.

**Left on the machine:** the task worktree, until the merge and teardown.

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| The deterministic summarizer runs on the event loop and can block it for seconds | bug | MEDIUM | guarded | `memory/memtrunk_memory/ingestion/summarizer.py:730` | ghcp-dedupe-3d5deb19dbc5 | https://github.com/pythonlessons/memtrunk/issues/279 |
| The turn filter scrubs every turn of a session whose turns are dropped, in the worker thread | debt | LOW | agent-ok | `memory/memtrunk_memory/ingestion/subagent_turn_windows.py:67` | `memory/memtrunk_memory/ingestion/subagent_turn_windows.py:67` | not filed: low risk |
| The mining stages scrub digests on the event loop | debt | LOW | agent-ok | `memory/memtrunk_memory/ingestion/consolidation.py:2536` | `memory/memtrunk_memory/ingestion/consolidation.py:2536` | not filed: low risk |
| Synthesis scrubs standing digests on the event loop | debt | LOW | agent-ok | `memory/memtrunk_memory/ingestion/consolidation.py:1176` | `memory/memtrunk_memory/ingestion/consolidation.py:1176` | not filed: low risk |
| The digest split scrubs a turn on the event loop | debt | LOW | agent-ok | `memory/memtrunk_memory/ingestion/digest_split.py:129` | `memory/memtrunk_memory/ingestion/digest_split.py:129` | not filed: low risk |
| Some large turn cases have a small margin against a quadratic parser | debt | LOW | agent-ok | `memory/tests/test_subagent_turn_filter.py:247` | `memory/tests/test_subagent_turn_filter.py:247` | not filed: low risk |
| The window part of the six tag cases cannot show a quadratic parser (docstring says so now) | doc | LOW | agent-ok | `memory/tests/test_subagent_turn_filter.py:218` | `memory/tests/test_subagent_turn_filter.py:218` | fixed in this run |
| A test comment gave a mutant time that depends on the mutant form | doc | LOW | agent-ok | `memory/tests/test_subagent_turn_filter.py:206` | `memory/tests/test_subagent_turn_filter.py:206` | fixed in this run |
