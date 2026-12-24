## Plan: No model or embedding call inside a write transaction

Four background jobs open a transaction and then wait for an embedding call or a model call. PostgreSQL cannot remove dead rows during that time. This change makes every slow call first, opens a short transaction after it, and checks again inside it what the plan depends on.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/125
**Branch:** fix/calls-outside-transactions
**Autonomy:** L3 (the owner granted it before the start)
**Test gate:** targeted

**Phases: 1**

1. **Phase 1: plan first, then write**
    - **Objective:** The digest, the semantic stage, the report facts and the turn facts hold no transaction while an embedding call or a model call runs.
    - **Risk:** HIGH. The change touches the erase check, the consent check and stored personal text.
    - **Files-touched:**
        - `memory/memtrunk_memory/ingestion/ingest_plan.py` (394 lines)
        - `memory/memtrunk_memory/ingestion/ingest_apply.py` (new, takes the apply half out of `consolidation.py`)
        - `memory/memtrunk_memory/ingestion/consolidation.py` (3114 lines, it must shrink)
        - `memory/memtrunk_memory/ingestion/consolidation_memory_gate.py`
        - `memory/memtrunk_memory/ingestion/agent_report_facts.py`
        - `memory/memtrunk_memory/ingestion/subagent_turn_facts.py`
        - `memory/memtrunk_memory/repositories/restatement.py`
        - tests under `memory/tests/`
        - `docs/`, `memory/README.md` and `CHANGELOG.md` where they describe the old order
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. No embedding call and no model call runs inside an open transaction of the four places.
        2. For each place, a PostgreSQL test holds the call and reads `pg_stat_activity`. No session of the job is `idle in transaction`.
        3. An erase during the call stops the write, in each place.
        4. A withdrawn consent during the call stops the write, in each place.
        5. The planning reads keep the raised statement timeout of the worker.
        6. The procedural tier still sees the facts of the same digest.
        7. A stored row that changed during the calls gives no lost update and no second retirement.
        8. The paid duplicate check stays charged once, also when the write rolls back.

**Design**

- `plan_ingest` has no shared session. Its database reads run in short sessions that close before each call.
- The digest plans the facts, then the procedures. The second plan gets the outcome of the first: the rows that it will insert, and the ids that it will retire.
- The digest row has no id at planning time. The apply step fills in the source ids.
- The transaction reads the targets of a fold or a retirement again. It uses the current confidence, importance, sources and state, and not the values of the plan.
- The consent check and the erase check run in the write transaction, after the inserts and before the commit.

**Risks/Followups**

- A fact that another writer stores during the calls is not a candidate of this plan. The duplicate sweep joins such a pair later. The same gap existed before for the time of the model call.
