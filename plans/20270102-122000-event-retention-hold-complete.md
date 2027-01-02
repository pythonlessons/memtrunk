## Plan Complete: Event retention hold for add-ons

**Plan:** `plans/20270102-122000-event-retention-hold-plan.md`
**Branch:** feat/event-retention-hold

An add-on can now keep injection events, their signals and their recall queries from the age sweep. The sweep deletes no event until the service has read the stored settings. Before, it could delete events that a longer stored window keeps.

**Phases Completed:** 1 of 1
1. Phase 1: Hold seam and settings guard

**All Files Created/Modified:**
- `memory/memtrunk_memory/shared/extensions.py`
- `memory/memtrunk_memory/service_workers.py`
- `memory/memtrunk_memory/repositories/injection_event.py`
- `memory/memtrunk_memory/repositories/memory_injection_query.py`
- `memory/tests/test_event_retention_hold.py`
- `memory/tests/test_injection_event_sweep.py`
- `memory/README.md`
- `CHANGELOG.md`

**Key Functions/Classes Added:**
- `MemoryExtension.event_retention_hold`
- `get_event_retention_hold`

**Test Coverage:**
- Total tests written: 24
- Run: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest tests/test_injection_event_sweep.py tests/test_event_retention_hold.py -q` in `memory/`: 26 passed, exit 0
- Run: `pytest -n 6 --dist=worksteal` on the 52 selected files in `memory/`: 5659 passed, 151 skipped, exit 0
- Run: `tests/test_event_retention_hold.py` on a temporary PostgreSQL with vector columns mapped to text: 24 passed, exit 0
- Run: `ruff check` and `mypy` on `memtrunk_memory` and `memtrunk_launcher`: exit 0
- Left to CI: the full memory suite on each Python version. The `memory-postgres` job lists its files by name and does not run the new file.

Test gate: targeted (52 files), full suite left to the MR pipeline

Revision cycles: 1

Phases sent back: 1

Reflection rows written: 1

**Follow-ups:**

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| The PostgreSQL job does not run the new hold cases | debt | LOW | agent-ok | memory/tests/test_event_retention_hold.py:1 | memory/tests/test_event_retention_hold.py | not filed: low risk |
