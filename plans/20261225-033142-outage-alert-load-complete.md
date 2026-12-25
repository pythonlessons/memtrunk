## Plan Complete: Model load in the embedder outage alert

The embedder outage alert now says that a model load still runs. A long first load stays an outage, and the project now states that.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/160
**Batch:** https://github.com/pythonlessons/memtrunk/issues/158, https://github.com/pythonlessons/memtrunk/issues/160
**PR:** https://github.com/pythonlessons/memtrunk/pull/167
**Branch:** fix/outage-alert-load

**Phases Completed:** 1 of 1
1. Phase 1: Alert text and first-load statement.

**Reviews**
- Phase review: NEEDS_REVISION, then APPROVED after one revision cycle. The cycle added a `disabled` test case and two README statements.
- Final whole-task review: APPROVED. It had one minor point about the changelog heading. A later commit moved the entry.

**Behavior**
- #160: an alert from a `loading` probe adds `A model load still runs.` The alert rule, title and metadata do not change.
- #158: the embedder accepts no request during the first load. Memory gets no answer, so the alert fires at `embedderHealthMinConsecutiveFailures`.
- A recovery event follows the first healthy probe after such an alert.
- The shipped compose file starts memory only after the embedder is healthy. A first `docker compose up` raises no alert.

**Choice not taken:** the embedder could answer `/healthz` during the first load. That changes the fail-at-startup design and the start order of the containers.

**All Files Created/Modified:**
- `memory/memtrunk_memory/observability/embedder_health_alert.py`
- `memory/tests/test_embedder_health_load_state.py`
- `embedder/tests/test_first_load.py` (new)
- `embedder/README.md`
- `CHANGELOG.md`
- The plan file and this report.

**Test Coverage:**
- New test functions: 4. One of them runs five cases.
- The reviewers broke each covered behavior in a copy, and a new test failed each time.
- Targeted run on the final code: 84 memory tests passed. The embedder first-load and tracked-file guard tests passed (22).
- `ruff check` and `mypy` passed for `memory/`. `ruff check` passed for `embedder/`.

Test gate: targeted (3 tests), full suite left to the MR pipeline

The `targeted-tests.py select` script chose these files, because they cover the diff.
- `embedder/tests/test_first_load.py`
- `memory/tests/test_embedder_health_alert.py`
- `memory/tests/test_embedder_health_load_state.py`

The run also ran `embedder/tests/test_public_surface_hygiene.py`, which guards tracked text.

**Not verified**
- Nobody ran a real embedder during a model download.

**Merge**
The merge follows only if CI passes, the host reports the PR mergeable and no protected path changed.

**Lessons and skills**
- The run is unattended, so it writes no lesson and creates no skill.
- Candidate lesson: none.

**Knowledge base updates:** none. The repository has no knowledge base folder.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| An embedder with provider none can raise an outage alert | bug | LOW | guarded | `memory/memtrunk_memory/clients/embedder_client.py:391` | ghcp-dedupe-9ba5fa69cb72 | https://github.com/pythonlessons/memtrunk/issues/165 |
| A long first model load can make the first compose start fail | debt | LOW | guarded | `docker-compose.yml:36` | ghcp-dedupe-58fa8fefe92e | https://github.com/pythonlessons/memtrunk/issues/166 |
| Framework gap: reviewer-rejection in skills/implementation-workflow/SKILL.md | debt | LOW | guarded | `skills/implementation-workflow/SKILL.md:1` | ghcp-dedupe-8fc951d5e9c5 | https://github.com/pythonlessons/ghcp-agent/issues/973 |
