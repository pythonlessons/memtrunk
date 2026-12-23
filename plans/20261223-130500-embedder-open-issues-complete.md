**Issue:** https://github.com/pythonlessons/memtrunk/issues/64

## Plan Complete: Fix the open embedder issues

Issues 64, 77, 79, 80, 81 and 82 are resolved on the branch `fix/embedder-open-issues`. The pull request of that branch holds the review record.

**Phases Completed:** 1 of 1
1. Phase 1: the six fixes

**What changed**
- 64: The resolver uses a local snapshot only when the model file and the four tokenizer files exist. Otherwise it asks the hub again. If a file is still absent, the load fails and names the file.
- 77: Startup logs one warning for a configured token that is not ASCII. The warning never shows the value. The bearer check did not change.
- 79: `/healthz` has the new field `embedderState`. The scale benchmark waits up to 120 seconds for a load. The embedder service version is 1.13.0.
- 80: `/rerank` requests share one reranker load and hold no thread while they wait. Each shared load runs on a thread of its own. While the reranker is off, `/rerank` answers 503 at once.
- 81: A log call hands the entry to the event loop of each reader with `call_soon_threadsafe`.
- 82: A test shows that a refused `/embed`, `/metrics` or `/rerank` request starts no model load.

**The `/healthz` answer**

The fields `status`, `embedder`, `reranker`, `rerankerEnabled`, `model`, `dim`, `rerankerModel` and `version` keep their names, types and meaning. The HTTP status stays 200.

| Case | Before | After |
|---|---|---|
| Loaded | `status: "ok"`, `embedder: true` | the same, plus `embedderState: "loaded"` |
| A load runs | `status: "degraded"`, `embedder: false` | the same, plus `embedderState: "loading"` |
| The last load failed | `status: "degraded"`, `embedder: false` | the same, plus `embedderState: "failed"` |
| Provider `none` | `status: "degraded"`, `embedder: false` | the same, plus `embedderState: "disabled"` |

**Review**
- The first independent review returned NEEDS_REVISION. It found that a partial snapshot could still load while the hub is offline. It also found that a `/rerank` request could join a load after a disable.
- Both findings are fixed, each with a test that failed before the fix.
- The second review returned APPROVED. It asked for one more exact README sentence, and the last commit has it.
- One finding stays open: the benchmark wait has no committed test. Issue 107 tracks it.

**Verification**
- `python -m pytest -q` in `embedder/`: 379 passed, 5 skipped, exit 0. Four skips need a cached model and one needs the network.
- `python -m pytest -q tests/test_public_benchmarks.py` in `memory/`: 80 passed, exit 0.
- `ruff check embedder_service` and the mypy command of the CI job: exit 0.
- The new tests failed on the old code, or a mutant made them fail.
- The load and log tests ran ten times on a busy host with no failure.
- An uncommitted test checked the benchmark wait against a mocked service: 6 passed.

**Limits**
- No real model download ran, and no Docker image was built.
- No test covers the single read of the load flag in `embedder_load_state`.
- Startup and `POST /config` still use the default executor for a load.
- `memtrunk_benchmarks/scale_bench.py` grew from 943 to 964 lines.

Test gate: targeted (16 tests), full suite left to the MR pipeline

Reason: `CLAUDE.md` declares `Test gate: targeted` and a CI pipeline. The selector chose 15 embedder test files and `memory/tests/test_public_benchmarks.py`.

Revision cycles: 1

Reflection rows written: 1

**Follow-ups**

| Title | Type | Risk | Autonomy | Evidence | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Scale benchmark: the wait for the embedder load has no test | debt | LOW | agent-ok | `memtrunk_benchmarks/scale_bench.py:455` | ghcp-dedupe-3de9133ca19c | https://github.com/pythonlessons/memtrunk/issues/107 |
| Memory: the embedder health probe drops embedderState | debt | LOW | guarded | `memory/memtrunk_memory/clients/embedder_client.py:337` | ghcp-dedupe-f15d20693828 | https://github.com/pythonlessons/memtrunk/issues/108 |
