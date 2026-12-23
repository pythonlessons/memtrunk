## Plan: Fix the open embedder issues

One branch and one pull request resolve six embedder issues. Each issue gets one commit.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/64
**Batch:** https://github.com/pythonlessons/memtrunk/issues/64, https://github.com/pythonlessons/memtrunk/issues/77, https://github.com/pythonlessons/memtrunk/issues/79, https://github.com/pythonlessons/memtrunk/issues/80, https://github.com/pythonlessons/memtrunk/issues/81, https://github.com/pythonlessons/memtrunk/issues/82
**Worktree:** `.claude/worktrees/embedder-open-issues` in the primary checkout
**Branch:** fix/embedder-open-issues

**Autonomy:** L3 (set by the owner in the request)

The issue comments name two earlier branches. Neither branch exists any more, so this work starts from `develop`.

**Phases (1)**

1. **Phase 1: The six fixes, one commit each**
    - **Objective:** Resolve issues 82, 64, 77, 80, 79 and 81, in this order.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `embedder/embedder_service/models.py` (735 lines)
        - `embedder/embedder_service/app.py` (470 lines)
        - `embedder/embedder_service/logging_.py`
        - `embedder/embedder_service/__init__.py`
        - `embedder/README.md`
        - `embedder/tests/test_embedder_load.py`
        - `embedder/tests/test_models_and_health.py`
        - `embedder/tests/test_app.py`
        - `embedder/tests/test_logs.py`
        - `embedder/tests/test_stats_endpoint.py`
        - `memtrunk_benchmarks/scale_bench.py` (943 lines, a few lines only)
        - `CHANGELOG.md`
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - 82: A refused `/embed`, `/metrics` or `/rerank` request starts no model load. An accepted request in the same test does start one.
        - 64: The resolver skips the download only when the model file and the four tokenizer files exist. A second call after a partial download asks the hub again. A folder that is still partial after that call is refused.
        - 77: Startup logs one warning for a configured token with non-ASCII characters. The log never holds the token.
        - 80: Each of the two model loads runs on a thread of its own. Requests that wait for the reranker hold no thread. A full default executor does not delay the embedder load.
        - 79: `/healthz` has the new field `embedderState` with `loaded`, `loading`, `failed` or `disabled`. The present fields keep their names, types and meaning. The scale benchmark waits for a load that runs.
        - 81: A log call on another thread hands the entry to the event loop with a thread-safe call. A closed loop or a full queue never breaks the log call.
        - CHECK: `ruff check embedder_service` in `embedder/`. EXPECT: exit 0.
        - CHECK: the mypy command of the embedder CI job in `embedder/`. EXPECT: exit 0.
        - CHECK: `python -m pytest -q` in `embedder/`. EXPECT: exit 0.
    - **Testing approach:** test-first for each behavior change. Issue 82 gets a mutant instead, because the behavior is correct today.

**Decisions**

- The required files are the model file, `config.json`, `tokenizer.json`, `tokenizer_config.json` and `special_tokens_map.json`. All three pinned revisions hold them. `fastembed` 0.9.1 raises when a tokenizer file is absent, but it treats an absent `config.json` or `special_tokens_map.json` as empty. A partial snapshot could then load with other token settings and no error.
- `embedderState` is a new field. `status` stays `ok` or `degraded`, because probes and clients read it today.
- `EMBEDDER_SERVICE_VERSION` moves from 1.12.0 to 1.13.0. Its own rule asks for a change when the `/healthz` contract changes. No package version changes.

**Risks/Followups**

- The scale benchmark tests live under `memory/`, and this branch changes nothing there. So the benchmark wait has no committed test.
- The memory service does not pass `embedderState` on, so an alert on a failed probe still cannot tell a running load from a failed one.
