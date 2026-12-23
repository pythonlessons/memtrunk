# Completion report: a held lock keeps no transaction open

**Plan:** `20261223-233500-advisory-lock-transaction-plan.md`
**Branch:** fix/advisory-lock-transaction
**Risk:** MEDIUM
Test gate: targeted, full suite left to the CI of the pull request

## Result

- `try_advisory_lock` ends its transaction right after it takes the lock. The lock belongs to the session, so it stays until the release.
- The same connection stays checked out until the release.
- A failed or cancelled release closes the connection, and PostgreSQL then releases the lock.
- A release that finds no lock logs a warning that names `MEMORY_DATABASE_DIRECT_URL`.

## Callers

| Caller | Work under the lock |
|---|---|
| Re-embed pass in `ingestion/enrichment.py` | One batch of embedding calls with pauses, and the backfill of chunk vectors |
| Signal scan in `observability/injection_signal_worker.py` | Up to 20 batches of events |

Both callers use sessions of their own for their work. The two other session-level uses, the worker lock and the listener, open no transaction.

## Evidence

- `tests/test_advisory_lock_pg.py` on PostgreSQL 16: 10 passed, exit 0. The file is in the PostgreSQL list of the CI.
- Each of these changes makes at least one of the ten tests fail: no commit, the commit outside the `try`, no close after a failed release, a release without a lock, and a release on a closed connection.
- `test_docs_contents.py`, `test_worker_singleton_lock.py` and `test_memory_enrichment_priority_lane.py` pass, with exit 0.
- `ruff` and `mypy` pass.
- A probe of the first review removed dead rows with `VACUUM` while the lock was held. Before the change, all 100 dead rows of another table stayed. With the change, all 100 went.

## Reviews

Revision cycles: 1
Reflection rows written: 1

The first review found no defect on a direct connection. It found that the texts described a transaction pooler wrongly, and it asked for more tests. Both are done. The verdict on the final commit is in the pull request.

## Known limits

- Behind a transaction pooler with no direct URL, the lock can stay held on a server connection of the pooler. The two passes can then stop until the pooler closes that connection. `docs/upgrading.md` says this. No test used a real pooler.
- Some passes hold a transaction of the memory pool while they call a model. They need a change of their own.
