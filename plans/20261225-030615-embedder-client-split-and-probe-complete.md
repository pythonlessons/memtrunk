## Plan Complete: Split the embedder client and fix the health probe

The embedder client module is split into five modules of 500 lines or fewer. The health probe now gives `unhealthy` for an answer that is not a JSON object. One PR holds both changes in separate commits.

**Issues:** https://github.com/pythonlessons/memtrunk/issues/159 and https://github.com/pythonlessons/memtrunk/issues/161
**PR:** https://github.com/pythonlessons/memtrunk/pull/171

**Phases Completed:** 2 of 2
1. Phase 1: Pure split of the client module and the alert test file. APPROVED.
2. Phase 2: Health probe handles a non-object answer. APPROVED.

The final review of the whole diff returned APPROVED. It ran on the tree after the merge of `develop`.

**All Files Created/Modified**
- `memory/memtrunk_memory/clients/embedder_client.py`
- `memory/memtrunk_memory/clients/embedder_types.py` (new)
- `memory/memtrunk_memory/clients/embedder_endpoints.py` (new)
- `memory/memtrunk_memory/clients/embedder_router.py` (new)
- `memory/memtrunk_memory/clients/embedder_control.py` (new)
- `memory/memtrunk_memory/shared/knob_defaults_ingest.py`, `knob_defaults_recall.py`, `knob_registry.py`, `settings.py` (comments only)
- `memory/tests/embedder_health_alert_support.py` (new)
- `memory/tests/test_embedder_health_alert.py`
- `memory/tests/test_embedder_health_load_state.py`
- `memory/tests/test_reranker_switch_push.py`, `test_reranker_background_push.py`, `test_memory_status_fields.py` (patch targets)
- `CHANGELOG.md`

**Changes to note**
- A patch of `effective_embedder_url`, `effective_embedder_token` or `effective_embedder_endpoints` on `embedder_client` no longer reaches the moved callers. It raises no error. Patch `embedder_endpoints`.
- The health cache now lives in `embedder_router`.
- The model identity moved to `embedder_endpoints`, to keep the imports acyclic.

**Test Coverage**
- One new test with five cases. It failed before the fix.
- The phase 1 review collected the full suite before and after the split. No test id was lost.
- Full memory suite on the merged tree: 16081 passed, 469 skipped, no failure.
- Embedder suite: 381 passed, 5 skipped.
- `ruff` and `mypy` passed in `memory/`.

Test gate: full (fallback: uncovered files `memory/memtrunk_memory/clients/embedder_control.py` and `memory/memtrunk_memory/clients/embedder_types.py`)

**Merge**
- The protected-path check found no match.
- The merge follows only if CI passes and the host reports the PR mergeable.
- No version bump. The `CHANGELOG.md` entry is under Fixed.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A reranker push test cannot fail on a non-empty embedder URL | debt | LOW | guarded | `memory/tests/test_reranker_switch_push.py:92` | ghcp-dedupe-73ee2c8717fc | https://github.com/pythonlessons/memtrunk/issues/172 |
| No test covers two resets in `reset_model_singletons` | debt | LOW | guarded | `memory/memtrunk_memory/clients/embedder_client.py:277` | ghcp-dedupe-7fe84dd3aa29 | https://github.com/pythonlessons/memtrunk/issues/173 |
| The scale benchmark reads the health answer with no type check | bug | LOW | guarded | `memtrunk_benchmarks/scale_bench.py:461` | ghcp-dedupe-0fe9a262efa1 | https://github.com/pythonlessons/memtrunk/issues/174 |
| The health probe does not check the field types of an object answer | bug | LOW | guarded | `memory/memtrunk_memory/clients/embedder_control.py:76` | ghcp-dedupe-bab6dd300418 | https://github.com/pythonlessons/memtrunk/issues/175 |

**Lessons and skills**
- The run is unattended, so it writes no lesson and creates no skill.
- Candidate lesson: when a split moves a patched function, update each patch to the owner module. A missed patch raises no error.
- Candidate lesson: a new module that no test imports directly makes the targeted selection fall back to the full suite.

**Knowledge base updates:** none. The repository has no knowledge base folder.
