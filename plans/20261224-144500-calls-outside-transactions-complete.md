# Completion report: no model or embedding call inside a write transaction

**Plan:** `20261224-113000-calls-outside-transactions-plan.md`
**Issue:** https://github.com/pythonlessons/memtrunk/issues/125
**Branch:** fix/calls-outside-transactions

Test gate: targeted (the files below), full suite left to the MR pipeline. CI had no result when this report was written.

## Result

- The digest, the semantic stage, the facts of an agent report and the turn facts of a subagent make every embedding call and every model call first. Then they open one short write transaction.
- PostgreSQL can remove dead rows while these calls wait.
- The write transaction reads each stored fact again before it changes it. A change of another writer during the calls is kept.
- The consent check and the erase check run in the write transaction, after the inserts and before the commit.
- The digest and the two mining stages also check the consent after the digest call, the synthesis call and each extract call, with no lock.
- On SQLite, a new row can take the id of an erased row. Such a row now counts as an erased target, and the write is discarded.

## What a user can notice

- A person can switch memory off for the account or for the project while a model call runs. Nothing is then stored. When it happens during the digest call, the synthesis call or an extract call, no later call follows.
- Before, the digest checked the account only, after its model calls. The two mining stages checked nothing.
- A digest that stops at the project switch waits like any session of a project that is off.
- There is no new setting and no migration. A normal run stores the same rows.
- For code that imports the package: `plan_ingest` lost `session` and `source_ids`. `ingest_facts` and `adjudicate` lost `session`. `digest_spend.charging_session` is gone. `add_daily_cost` keeps `session` for an extension package.

## Acceptance criteria

| Criterion | Result | Tests |
|---|---|---|
| No call inside an open transaction | Met for the four places and for the procedural stage | `test_calls_outside_transactions_pg.py`. It holds each call and reads `pg_stat_activity` |
| An erase during a call stops the write | Met | `test_calls_outside_transactions.py`, `test_calls_outside_transactions_pg.py`, `test_erase_during_model_call.py`, `test_memory_retention_pg.py` |
| A withdrawn consent during a call stops the write | Met for the account and for the project | The two new files |
| No later call follows a withdrawal | Met for the digest call, the synthesis call, both extract calls and both report calls | `test_calls_outside_transactions.py` |
| A reused id on SQLite does not hide an erased target | Met | `test_reused_target_ids.py` |
| The planning reads keep the raised statement timeout | Met for the three places that raised it before | `test_calls_outside_transactions_pg.py` |
| The procedures still see the facts of the same digest | Met | `test_calls_outside_transactions.py`. These tests also pass on the old code |
| No lost update and no second retirement | Met, see the limit below | Both new files |
| A paid duplicate check is charged one time | Met, also after a rollback and a cancel | `test_failed_digest_spend.py`, `test_adjudicator_charge_cancel.py` |

## Evidence

- `test_calls_outside_transactions.py`: 117 passed. `test_reused_target_ids.py`: 5 passed. `test_calls_outside_transactions_pg.py`: 67 passed on PostgreSQL 16 with pgvector.
- `test_memory_retention_pg.py`, the turn facts files, the statement timeout file, the sweep file and the dense search settings file for PostgreSQL: 140 passed, 1 skipped.
- 77 SQLite files that use a changed module, in two runs: 4690 passed and 21 skipped, then 1155 passed.
- `test_public_qa_consolidation.py` and `test_locomo_benchmark_metrics.py`: 142 passed. Two tests of the second file hit their time limits in an earlier run on a loaded host.
- With the package code from before the change, the tests for idle transactions, consent, folds and closed facts fail.
- Each guard has a mutant that makes a test fail. The fixes of the two reviews have 16 such mutants.
- `ruff check` and `mypy` pass.

Left to CI: the full suite, `test_hidden_row_counts_pg.py`, `test_nearest_semantic_facts_pg.py` and 11 other files `test_public_qa_*.py`.

## Known limits

- Two write transactions that change the same fact at the same moment can still lose one step of its confidence or one source. A row lock would close this gap. It would also add a new lock order.
- A claim can still fold into a fact that another writer closed during the call. This is the behavior of before, and a test pins it.
- Two sessions can state the same new claim during the calls. Both rows then stay until the duplicate sweep joins them.
- The semantic stage reads with the default statement timeout, as before.
- A withdrawal during the embedding of the digest, a claim embedding or an adjudicator call stops the write. It does not stop the later calls of that plan, the plan of the procedures or the embedding of the roll-up. Before, the digest did the same.
- The roll-up compares an earlier digest by event time, text and session. A new row that matches all three under the same id would pass. This comes from reading the code, and no test covers it.
- After an erase, the procedural stage does not mine the other digests of that group again. This is the behavior of before.
- Nobody measured the number of dead rows before and after the change.

Revision cycles: 2

Reflection rows written: 2

## Follow-ups

| Title | Type | Risk | Evidence | Issue |
|---|---|---|---|---|
| Two writers can lose one confidence step of a fact | bug | LOW | `memory/memtrunk_memory/ingestion/ingest_apply.py` | not filed: no issue writes from this session |
| The procedural stage does not retry the digests that an erase left | bug | LOW | `memory/memtrunk_memory/ingestion/consolidation.py` | not filed: no issue writes from this session |
| On SQLite, the tick can stamp a new row that took the id of an erased digest | bug | LOW | `memory/memtrunk_memory/ingestion/consolidation.py` | not filed: no issue writes from this session |
| The semantic stage reads with the 5 second timeout | debt | LOW | `memory/memtrunk_memory/ingestion/consolidation.py` | not filed: no issue writes from this session |
