## Plan: Type the health probe answer and show a disabled embedder

The health probe copies most `/healthz` fields without a type check, and it reports a disabled embedder as `unhealthy`. One phase fixes both in the probe and in the readers of its status.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/175
**Batch:** https://github.com/pythonlessons/memtrunk/issues/175, https://github.com/pythonlessons/memtrunk/issues/209
**Worktree:** `.claude/worktrees/embedder-probe-answer`
**Branch:** `fix/embedder-probe-answer`

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Assumptions** (recommended defaults, taken in the unattended run)
- A `/healthz` field with a wrong JSON type reads as if the embedder did not send it.
- The probe `status` is `ok` only when `embedder` is the JSON value `true`.
- The probe `status` is `disabled` when `embedder` is not `true` and `embedderState` is `disabled`.
- The connection test answers `ok: false` with an error text for a disabled embedder, because it cannot embed.
- The router does not prefer a `disabled` endpoint. It treats it as it treats an `unhealthy` one.
- The console UI is not in this repository. It reads the status from the connection test and the health row.

**Phases 1**
1. **Phase 1: Probe answer types and the `disabled` status**
    - **Objective:** Each field of the probe answer has a stated type, and a disabled embedder shows as `disabled`.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `memory/memtrunk_memory/clients/embedder_control.py` (290 lines)
        - `memory/memtrunk_memory/clients/embedder_router.py` (294 lines)
        - `memory/memtrunk_memory/clients/embedder_client.py` (445 lines, docstring text only, no growth)
        - `memory/memtrunk_memory/admin/embedder.py` (81 lines)
        - `memory/memtrunk_memory/service_workers.py` (291 lines)
        - `memory/memtrunk_memory/observability/embedder_health_alert.py` (166 lines, docstring text only)
        - `memory/tests/test_embedder_probe_answer.py` (new)
        - `memory/tests/test_embedder_health_load_state.py` (228 lines)
        - `memory/README.md`
        - `CHANGELOG.md`
    - **Parallel-safe:** no (one phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - A wrong type of `embedder`, `model`, `dim`, `reranker`, `rerankerModel`, `rerankerEnabled`, `version` or `embedderState` gives the stated value, with a test for each field. A boolean `dim` counts as a wrong type.
        - `embedder` as the string `"false"` gives `status: unhealthy`.
        - An answer with `embedder: false` and `embedderState: disabled` gives `status: disabled`.
        - The connection test answers `ok: false` for such an embedder, and its `error` says that the embedder is disabled. The text for a missing URL does not change.
        - A disabled embedder counts no failure and records no alert.
        - `denseLive` is `false` and the router does not prefer the endpoint when its cached status is `disabled`.
        - `CHECK:` in `memory/`, `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest tests/test_embedder_probe_answer.py tests/test_embedder_health_load_state.py tests/test_embedder_health_alert.py tests/test_embedder_health_release.py tests/test_embedder_reset.py tests/test_memory_status_fields.py tests/test_memory_admin_dispatch.py -p no:cacheprovider -q`
        - `EXPECT:` exit status 0.
        - `CHECK:` in `memory/`, `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` and `python -m mypy memtrunk_memory ../memtrunk_launcher`
        - `EXPECT:` exit status 0 for each command.
    - **Tests to Write:** probe field types (parametrized), `embedder` truthiness, probe `disabled` status, connection test for a disabled embedder, router and liveness for a `disabled` cached status.
    - **Steps:**
        1. Write the failing tests.
        2. Add the type checks and the `disabled` status in `probe_embedder_health`, and state the rule in its docstring.
        3. Update the connection test, the router health check, the sampler failure count and the stale docstrings.
        4. State the behavior in `memory/README.md` and under `## [Unreleased]` in `CHANGELOG.md`.
        5. Run the targeted tests, the red controls and the lint gates.

**Risks/Followups**
- A very large integer `dim` still fails the database write (`memory/memtrunk_memory/service_workers.py:222`). The type is right, so it is outside both issues.

## Phase outcomes
- Phase 1: APPROVED. No revision cycle. Targeted tests, lint and type checks passed.
- Two reviewer MINOR findings. The stale probe docstring is fixed. An older changelog entry keeps its text, because it is a record.
- The fix also covers `embedder/README.md`, one router docstring and the `denseLive` reason text.
