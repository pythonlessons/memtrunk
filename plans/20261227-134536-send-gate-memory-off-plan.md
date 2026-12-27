## Plan: Read the memory state before each model request of a job

Each job opens a context-local send gate. The transport reads the gate directly before each model request. A refusal latches, so no further request of the job leaves, and the job goes back to the queue through the present release path.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/227
**Worktree:** `.claude/worktrees/send-gate-memory-off`
**Branch:** fix/send-gate-memory-off

**Autonomy:** L3 (unattended policy on, CLAUDE.md:25)

**Classification:** clear requirements, HIGH blast radius (data exposure path). The phase risk is MEDIUM. The change only adds refusals, it fails closed, and it changes no schema, sign-in path or public API.

**Assumptions**
- The report stages (agent report, report facts, turn facts) are jobs that send stored text. They are in scope.
- The enrichment worker is out of scope. The issue does not name it, it has no queue job, and its section `Scope` asks to report other findings as follow-ups. The census test lists its send sites as named gaps.
- The gate runs the present `require_memory_still_on` read. The duplicate sweep uses the user verdict, because a sweep can have no project.
- Local mode keeps its behavior. The present mid-job reads already read the project switches there.
- Sends of the extension hook `judge_after_digest` are not in this repository.

**Design**
- `shared/send_gate.py` holds a `ContextVar` with the check, the event loop, the latched refusal and a sent count. With no scope, each check does nothing, so live recall does not change.
- The scope exit raises the latched refusal, also when an inner `except` swallowed it. It never replaces a `BaseException`.
- The LLM check sits in `ApiSummarizer._post_once` above `meter.begin_attempt()`, so a refused send costs nothing.
- The remote embedder check sits in `_RemoteModelClient._post`. It runs on the stored loop from the worker thread. It waits for a bounded time, and a timeout refuses the send.
- A refusal must not mark an embedder endpoint as unhealthy.
- `require_memory_on` raises a latched refusal first, so a refused job writes nothing.
- `ingestion/job_send_scope.py` opens the spend meter scope and the send gate together.
- Line limits: no file over 500 lines grows.

**Phases 2**

1. **Phase 1: Send gate, transport checks and job scopes**
    - **Objective:** Every model request of the digest job, the mining stages and the report stages reads the memory state.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `memory/memtrunk_memory/shared/send_gate.py` (new)
        - `memory/memtrunk_memory/ingestion/job_send_scope.py` (new)
        - `memory/memtrunk_memory/ingestion/summarizer.py` (1780 lines, no growth)
        - `memory/memtrunk_memory/ingestion/consolidation.py` (2889 lines, no growth)
        - `memory/memtrunk_memory/ingestion/subagent_turn_facts.py` (528 lines, no growth)
        - `memory/memtrunk_memory/ingestion/consolidation_memory_gate.py` (245 lines)
        - `memory/memtrunk_memory/ingestion/mining_spend.py` (168 lines)
        - `memory/memtrunk_memory/ingestion/agent_report_facts.py` (255 lines)
        - `memory/memtrunk_memory/clients/embedder_router.py` (293 lines)
        - `memory/tests/test_send_gate.py` (new)
        - `memory/tests/test_send_gate_jobs.py` (new)
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - Memory off between two requests of one job: exactly one request leaves.
        - The same holds for a chunk, a stricter retry, a truncation retry, an LLM failover candidate, an embedder failover candidate, the synthesis, the claim embed, the adjudicator, the fact and procedure stages and the turn-facts windows.
        - A refused digest job is pending again, counts no failed attempt and is charged only for the sent calls.
        - A failed read sends nothing.
        - Local mode without sign-in behaves as before.
        - CHECK: in `memory/`: `.venv/bin/ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` EXPECT: exit 0
        - CHECK: in `memory/`: `.venv/bin/python -m mypy memtrunk_memory ../memtrunk_launcher` EXPECT: exit 0
        - CHECK: in `memory/`: `MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest -n 2 -p no:cacheprovider -q tests/test_send_gate.py tests/test_send_gate_jobs.py` EXPECT: exit 0
    - **Tests to Write:** one behavior case for each item above, with a real `ApiSummarizer` over `httpx.MockTransport`.
    - **Steps:**
        1. Add the gate module and the scope module.
        2. Add the two transport checks and the latch check in `require_memory_on`.
        3. Open the scopes at each job entry. Move the limiter wait of the turn windows above the consent read.
        4. Add the tests and prove each guard with a red control.

2. **Phase 2: Duplicate sweep, sender census and docs**
    - **Objective:** The sweep refuses a person with memory off, and a new sender without a read fails a test.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `memory/memtrunk_memory/ingestion/dedup_sweep.py` (945 lines, shrinks)
        - `memory/memtrunk_memory/ingestion/dedup_sweep_spend.py` (new, pure move)
        - `memory/tests/test_send_gate_dedup_sweep.py` (new)
        - `memory/tests/test_model_send_census.py` (new)
        - `memory/README.md`
        - `CHANGELOG.md`
    - **Parallel-safe:** no, depends on phase 1
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - A sweep for a person with memory off sends nothing and its report names the reason.
        - Memory off between two sweep requests: exactly one request leaves, no verdict is applied and no row is stamped.
        - A failed read sends nothing and the reason says that the state was not read.
        - The census test fails for a new sender in a new file, and for a new transport call.
        - CHECK: in `memory/`: `MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest -n 2 -p no:cacheprovider -q tests/test_send_gate_dedup_sweep.py tests/test_model_send_census.py` EXPECT: exit 0
    - **Tests to Write:** sweep refusal cases, census table, stale entry and scanner self-test.
    - **Steps:**
        1. Move `_sweep_spend` and `_charge_sweep` to the new module without a behavior change.
        2. Add the refusal before the sweep and the gate around `adjudicate`.
        3. Add the census test.
        4. Update the README and add the `Unreleased` entry.

**Phase outcomes**
- Phase 1: APPROVED. Built as planned, with two more test files and a support module. A refused first request owes nothing. Two report test cases now turn Deep memory on, and the reviewer confirmed that production cannot produce the old state. Open MINOR items go into phase 2: the scope of the `judge_after_digest` hook, one docstring and one test deadline.
- Phase 2: APPROVED after one revision cycle. The first review found the `dedup_labels` hook of the two report stages outside a send scope. Changes against the plan: the sweep also reads the verdict after its last adjudicator request. Both extension hooks run in a send scope. The sweep label code is in `ingestion/dedup_sweep_labels.py`. The census scanner is in `memory/tests/model_send_census_support.py`.

**Risks/Followups**
- The enrichment worker sends stored turns to a remote embedder and does not read the hard off: `memory/memtrunk_memory/ingestion/enrichment.py:644`.
- The gate adds one state read for each model request of a job. The cost is not measured.
