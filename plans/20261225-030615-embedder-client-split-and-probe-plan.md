## Plan: Split the embedder client and fix the health probe

Split the oversized embedder client module by responsibility. Then make the health probe handle an answer that is not a JSON object.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/159
**Batch:** https://github.com/pythonlessons/memtrunk/issues/159, https://github.com/pythonlessons/memtrunk/issues/161
**Worktree:** `.claude/worktrees/embedder-client-split`
**Branch:** refactor/embedder-client-split
**Autonomy:** L3 (unattended policy `on`, `CLAUDE.md` line 20)
**Test gate:** targeted

**Assumptions**
- Each issue gives its expected result, so no question blocks the work.
- The split comes first, because the file-size rule requires it before new lines.
- One PR holds both changes, as the run rules require. The split and the fix stay in separate commits.
- The split of the alert test file is part of the second issue, because its context names that file.

**Phases (2)**

1. **Phase 1: Pure split of the client module and the alert test file**
    - **Objective:** Each resulting file has 500 lines or fewer. Behavior and public names stay the same.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `memory/memtrunk_memory/clients/embedder_client.py` (now 1240 lines)
        - `memory/memtrunk_memory/clients/embedder_types.py` (new: protocols, failure kind, fakes)
        - `memory/memtrunk_memory/clients/embedder_endpoints.py` (new: connection values, endpoint list, provider choice)
        - `memory/memtrunk_memory/clients/embedder_router.py` (new: remote clients, health cache, weighted routing)
        - `memory/memtrunk_memory/clients/embedder_control.py` (new: health probe, dimension check, config push)
        - `memory/tests/test_embedder_health_alert.py` (now 558 lines)
        - `memory/tests/embedder_health_alert_support.py` (new: shared constants, builders and fixtures)
        - `memory/tests/test_embedder_health_load_state.py` (import source only)
        - `memory/tests/test_reranker_switch_push.py` (patch targets only)
        - `memory/tests/test_reranker_background_push.py` (patch targets only)
        - `memory/tests/test_memory_status_fields.py` (patch targets only)
        - `memory/memtrunk_memory/shared/knob_defaults_ingest.py` (comment only)
        - `memory/memtrunk_memory/shared/knob_defaults_recall.py` (comment only)
        - `memory/memtrunk_memory/shared/knob_registry.py` (comment only)
        - `memory/memtrunk_memory/shared/settings.py` (comment only)
    - **Design:**
        - The old module keeps the lazy factories, the model identity, the batch embed functions and the public names.
        - No new module imports the old module.
        - A caller of a patched function reads it from its owner module at call time.
        - Tests patch the name on the owner module. Only the patch target changes in those tests.
        - Small reset helpers replace the direct reset of globals that move.
    - **Parallel-safe:** no, phase 2 depends on it
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - Each file that the split creates or shrinks has 500 lines or fewer.
        - Each name that the old module offered still imports from it. CHECK: compare the top-level names before and after. EXPECT: no missing name that code or a test imports.
        - The same test ids exist before and after, apart from the file that holds them.
        - CHECK: the covering tests, run in `memory/`. EXPECT: the same pass and skip counts as before the split.
        - CHECK: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` in `memory/`. EXPECT: exit 0.
        - CHECK: `python -m mypy memtrunk_memory ../memtrunk_launcher` in `memory/`. EXPECT: exit 0.
2. **Phase 2: Health probe handles a non-object answer**
    - **Objective:** A `/healthz` answer that is valid JSON but not an object gives `unhealthy` with an error text.
    - **Risk:** LOW
    - **Files-touched:**
        - `memory/memtrunk_memory/clients/embedder_control.py`
        - `memory/tests/test_embedder_health_load_state.py`
        - `CHANGELOG.md` (an entry under `## [Unreleased]`, `### Fixed`)
    - **Parallel-safe:** no, depends on phase 1
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - A test sends a list, a string, a number, a boolean and `null`. Each gives status `unhealthy` with a non-empty error text.
        - The new test fails without the fix.
        - CHECK: `python -m pytest tests/test_embedder_health_load_state.py -q` in `memory/`. EXPECT: exit 0.
    - **Tests to Write:** `test_probe_answer_that_is_not_an_object_is_unhealthy`

**Phase outcomes**
- Phase 1: APPROVED. The split is done and no test id is lost. Open items: a weak assertion at `memory/tests/test_reranker_switch_push.py:92`, and no test for two reset calls in `reset_model_singletons`.
- Phase 2: APPROVED. An answer that is not a JSON object now gives `unhealthy`. The new test failed before the fix. Open item: the probe does not check field types.

**Risks/Followups**
- The patch targets move in three test files. A missed target can make a test pass without its patch. The review checks each target.
- `memtrunk_benchmarks/scale_bench.py:460` reads the health answer with no type check.
