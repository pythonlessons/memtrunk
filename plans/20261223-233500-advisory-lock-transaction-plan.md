# Plan: a held lock keeps no transaction open

**Branch:** fix/advisory-lock-transaction
**Risk:** MEDIUM
**Test gate:** targeted. CI runs the full suite and the PostgreSQL tests.

## Objective

`try_advisory_lock` takes a session-level lock inside a transaction and keeps that transaction open while the caller works. An open transaction with a snapshot stops PostgreSQL from removing newer dead rows. The two callers are the re-embed pass and the injection signal scan, and both can work for minutes.

## Rules

- The transaction ends right after the lock is taken. The lock belongs to the session, so it stays until the release.
- The same connection stays checked out until the release.
- A failed or cancelled release closes the connection. PostgreSQL then releases the lock.
- Behind a transaction pooler, the lock needs `MEMORY_DATABASE_DIRECT_URL`. The two other session-level uses, the worker lock and the listener, already need it. Without it, the lock can stay held on a server connection of the pooler, and the passes then skip. A release that finds no lock logs a warning that names the setting.

## Acceptance criteria

- While the lock is held, its connection has the state `idle` and no `backend_xmin`, and another connection cannot take the lock. The test fails without the change.
- After the block, after an error and after a cancel, another connection can take the lock.
- After a failed release, another connection can take the lock.

## Not in this change

Some passes hold a transaction of the memory pool while they call a model. They need a change of their own.
