**Issue:** https://github.com/pythonlessons/memtrunk/issues/96
**Also:** https://github.com/pythonlessons/memtrunk/issues/101

## Plan: Charge every paid call of a digest, also when the digest fails

Two paths lose spend. A rollback of the write transaction removes the charge of the adjudicator call when the spend buffer is off (#96). A digest that fails or defers never charges its calls (#101). The daily spend then shows less than the real spend, and a user can pass the daily cap.

**Branch:** fix/digest-spend-rollback

### Design

**A charge that survives a rollback (#96).** `repositories/digest_spend.py` gets the context manager `charging_session(sm)`. It opens a session like `sm()`. A charge that names this session does not touch the transaction. It joins a list of the session and an in-process total. When the session has closed, by commit, rollback or cancel, each charge goes through `add_daily_cost` without a session. So the charge gets its own transaction, or it joins the buffer when the buffer is on.

- `get_daily_cost` and `reserve_daily_cost` count the in-process total. So the second adjudicator call of one digest still sees the charge of the first.
- The write needs no second connection while the first transaction is open. On SQLite that connection would wait for the write lock of the first one.
- The four write transactions that can call the adjudicator use the new context manager: the digest, the report facts, the turn facts and the mining group.
- A plain session keeps the old behavior: the charge joins the transaction of the caller.

**A failed digest charges its calls (#101).** The worker creates the spend meter of an item before the digest starts. Each failure path (stall, time ceiling, deferral, counted failure, cancel) charges the meter before it releases the job. It charges nothing when the meter holds no attempt.

- The rule of the meter does not change. Known costs are summed. When one attempt has an unknown cost, the charge is at least the estimate of the digest.
- A digest call that starts ahead of its job (`consolidationLookahead`) records into the meter of its job from the start. So a failed or unused call ahead is charged too.
- A nested meter (synthesis, adjudicator) that ends by an exception hands its attempts to the meter of the item. So a stall inside such a call is charged.
- A request that never reached a server (no connection) is a known zero. Without this, a model server that is down would use up the daily cap of a user with no paid call.

**Phases: 1**

1. **Phase 1: spend survives a rollback and a failure**
    - **Risk:** MEDIUM. Spend accounting on several failure paths.
    - **Files-touched:**
      - `memory/memtrunk_memory/repositories/digest_spend.py` (303 lines)
      - `memory/memtrunk_memory/repositories/consolidation_jobs.py` (added in the revision)
      - `memory/memtrunk_memory/ingestion/spend_meter.py` (251 lines)
      - `memory/memtrunk_memory/ingestion/consolidation.py` (2987 lines, a few lines only, no move of code)
      - `memory/memtrunk_memory/ingestion/adjudicator.py` (542 lines, a few lines only)
      - `memory/memtrunk_memory/ingestion/agent_report_facts.py`, `subagent_turn_facts.py` (one line and its import)
      - `memory/memtrunk_memory/ingestion/summarizer.py` (a few lines only)
      - `memory/tests/test_failed_digest_spend.py` (new)
      - `memory/tests/test_digest_spend_accumulator.py`
      - one PostgreSQL test in a file that the PostgreSQL job of CI runs
      - `CHANGELOG.md`
    - **Parallel-safe:** no (single phase)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - After a rollback of the digest, the report facts, the turn facts and the mining group, the stored daily spend holds the adjudicator charge one time.
      - After a commit, the stored daily spend is the digest charge plus the adjudicator charge, each one time, with the buffer off and on.
      - A digest that stalls after a paid chunk, reaches its ceiling, or gets a refused reply charges its recorded calls. The value is exact when the reply names its cost.
      - A digest that failed before any call, or that never reached a server, charges nothing.
      - The fallback summarizer stops at its cap after failed paid digests.
      - Each new test fails without the change.
      - CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_failed_digest_spend.py tests/test_digest_spend_accumulator.py` in `memory/`. EXPECT: exit 0.
      - CHECK: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` in `memory/`. EXPECT: exit 0.
      - CHECK: `python -m mypy memtrunk_memory ../memtrunk_launcher` in `memory/`. EXPECT: exit 0.

**Risks/Followups**
- A process that ends between the end of the transaction and the write of the charge loses that charge. The same limit exists for the buffer.
- A 5xx or a 429 reply does not prove that nothing was billed. Such an attempt counts with the estimate, as it does today for a digest that succeeds after a failover.
- The fact and procedure extraction calls of the mining stage charge nothing at all today. This is a separate finding.

**Phase 1 outcome**
- One revision followed the first review.
- `release` and `fail` of a job now change only a claimed job. Before the revision, a cancel or a deadline during the new charge write could reset a finished job.
- A charge write now ends before a cancel goes on.
