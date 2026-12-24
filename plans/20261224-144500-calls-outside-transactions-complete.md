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

## What a user can notice

- A person can switch memory off for the account or for the project while a model call runs. The digest and the two stages that mine old digests now store nothing in that case. Before, the digest checked the account only, and the two mining stages checked nothing at the write.
- A digest that stops at the project switch waits like any session of a project that is off.
- There is no new setting and no migration. A normal run stores the same rows.

## Acceptance criteria

| Criterion | Result | Tests |
|---|---|---|
| No call inside an open transaction | Met for the four places and for the procedural stage | `test_calls_outside_transactions_pg.py`. It holds each call and reads `pg_stat_activity` |
| An erase during a call stops the write | Met | `test_calls_outside_transactions.py`, `test_calls_outside_transactions_pg.py`, `test_erase_during_model_call.py`, `test_memory_retention_pg.py` |
| A withdrawn consent during a call stops the write | Met for the account and for the project | The two new files |
| The planning reads keep the raised statement timeout | Met for the three places that raised it before | `test_calls_outside_transactions_pg.py` |
| The procedures still see the facts of the same digest | Met | `test_calls_outside_transactions.py`. These tests also pass on the old code |
| No lost update and no second retirement | Met, see the limit below | Both new files |
| A paid duplicate check is charged one time | Met, also after a rollback and a cancel | `test_failed_digest_spend.py`, `test_adjudicator_charge_cancel.py` |

## Evidence

- `test_calls_outside_transactions.py`: 91 passed. `test_calls_outside_transactions_pg.py`: 65 passed on PostgreSQL 16 with pgvector.
- `test_memory_retention_pg.py`, the turn facts files, the statement timeout file and the sweep file for PostgreSQL: 116 passed.
- The SQLite files that import a changed module pass. Two tests of `test_locomo_benchmark_metrics.py` hit their time limits on a loaded host. One of them takes 184 seconds with this change and 178 seconds without it. The other one was not compared.
- With the package code from before the change, the tests for idle transactions, consent, folds and closed facts fail.
- Each guard has a mutant that makes a test fail.
- `ruff check` and `mypy` pass.

Left to CI: the full suite, `test_dense_search_gucs_pg.py`, `test_hidden_row_counts_pg.py`, `test_nearest_semantic_facts_pg.py` and 11 files `test_public_qa_*.py`.

## Known limits

- Two write transactions that change the same fact at the same moment can still lose one step of its confidence or one source. A row lock would close this gap. It would also add a new lock order.
- A claim can still fold into a fact that another writer closed during the call. This is the behavior of before, and a test pins it.
- Two sessions can state the same new claim during the calls. Both rows then stay until the duplicate sweep joins them.
- The semantic stage reads with the default statement timeout, as before.
- After an erase, the procedural stage does not mine the other digests of that group again. This is the behavior of before.
- Nobody measured the number of dead rows before and after the change.

Revision cycles: 0

Reflection rows written: 0

## Follow-ups

| Title | Type | Risk | Evidence | Issue |
|---|---|---|---|---|
| Two writers can lose one confidence step of a fact | bug | LOW | `memory/memtrunk_memory/ingestion/ingest_apply.py` | not filed: no issue writes from this session |
| The procedural stage does not retry the digests that an erase left | bug | LOW | `memory/memtrunk_memory/ingestion/consolidation.py` | not filed: no issue writes from this session |
| The semantic stage reads with the 5 second timeout | debt | LOW | `memory/memtrunk_memory/ingestion/consolidation.py` | not filed: no issue writes from this session |
