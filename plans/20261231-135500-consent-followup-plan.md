**Issue:** https://github.com/pythonlessons/memtrunk/issues/293

# Plan: follow up the consent and removal fix

Related issues: https://github.com/pythonlessons/memtrunk/issues/295 and https://github.com/pythonlessons/memtrunk/issues/296.

**Branch:** `fix/consent-followup-293`

## State

Pull request https://github.com/pythonlessons/memtrunk/pull/302 is merged into `develop`. It names all three issues. The issues are still open.

## Phase 1: check the merged fix

- **Risk:** HIGH. A missing restriction can expose stored text.
- **Files-touched:** none.
- **Parallel-safe:** no.
- **Leaves system working:** YES.
- **Acceptance criteria:**
  - A user with memory off gets no new captured turn. A user with only a Deep memory forbid keeps capture. Tests cover both.
  - After a principal delete or prune, the duplicate sweep sends no stored memory of a user with an admin Deep forbid to a model or an embedder. A test runs the sweep.
  - After a principal delete or prune, the waiting turns of an opted-out project reach no embedder. A test shows it.
  - Each guard of the fix has a test that fails without the guard.

## Phase 2: close the gaps that phase 1 finds

- **Risk:** HIGH.
- **Parallel-safe:** no. It depends on phase 1.
- **Leaves system working:** YES.
- **Files-touched:** set after phase 1. `memory/memtrunk_memory/repositories/principals.py` holds 665 lines and must not grow.
- **Acceptance criteria:** each gap has a test that fails without its fix. No change deletes data that a user did not ask to delete.

## Gaps that phase 2 closes

- Live capture read no memory switch. With auth on, `capture_turns` now stores no turn of a user for whom memory is off.
- No test failed without the single snapshot of `require_owners_memory`. A test with a file database now does.
- No test failed without `REPEATABLE READ` in that function on PostgreSQL. A PostgreSQL case now does.
- The PostgreSQL case of the principal delete did not run in CI. The host file `test_project_share_pg.py` now runs it.
- The documents did not give a repair for a user that an older version deleted. They also did not name the new transaction and wait behaviour.

**Files touched:** `memory/memtrunk_memory/_facade/capture.py`, one docstring in `memory/memtrunk_memory/shared/capture.py`, `memory/tests/test_consent_boundaries.py`, `memory/tests/test_memory_off_capture_and_repair.py`, `memory/tests/principal_mirror_pg_cases.py` (was `test_principal_delete_memory_off_pg.py`), `memory/tests/test_project_share_pg.py`, `memory/README.md`, `docs/upgrading.md`, `docs/how-it-works.md`, `CHANGELOG.md`.

## Decisions

Each open question takes the option that protects privacy best and deletes no extra data.

- Live capture reads the memory state once for each batch and takes no consent lock. A switch that goes off after the read does not stop that write. The direct remember write behaves in the same way.
- A dropped turn counts as `rejected`, so the response shape does not change.
