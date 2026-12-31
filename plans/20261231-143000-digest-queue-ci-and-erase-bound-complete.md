**Issue:** https://github.com/pythonlessons/memtrunk/issues/230

# Completion report: digest queue tests in CI, and the accepted erase bound

Related issue: https://github.com/pythonlessons/memtrunk/issues/193.
Pull request: https://github.com/pythonlessons/memtrunk/pull/306.

## Result

- The PostgreSQL job of CI now runs the digest queue cases. No workflow file changed.
- A new PostgreSQL test reads the open digests in pages with the `after` cursor.
- The documentation records the accepted bound of 100,000 memory rows for one session erase.

## Decisions

- **Digest queue tests:** a file that CI already lists imports the cases. This gives the coverage without a workflow change.
- **Erase bound:** keep 100,000 rows. The maintainer delegated the choice. A larger bound held one statement at two thirds of the statement limit. The choice deletes no data.

## Tests

- Statement timeout file and revision 0026 file on PostgreSQL 16: 46 passed, 0 skipped. 5 of these need no database.
- The full PostgreSQL file list of the CI job: 540 passed, 0 skipped, before the pull request.
- Broken forms of the cursor condition make the new test fail.
- Public surface guard: 31 passed.
- An independent review approved the change.
- Left to CI: the full SQLite suite, `mypy` and the other Python versions.

## Known limits

- The new test does not fail when `id` leaves the `ORDER BY` of the digest read. The index order is probably the reason.
- Some other PostgreSQL test files are still not in the CI list. This change does not cover them.
- One digest queue case took up to 40 seconds on a loaded machine. The limit for one test is 120 seconds.
