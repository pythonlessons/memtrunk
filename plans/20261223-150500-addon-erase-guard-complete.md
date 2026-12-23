# Completion report: erase guard for shown facts and for add-on hooks

**Plan:** `20261223-150500-addon-erase-guard-plan.md`
**Branch:** docs/addon-erase-guard
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/111
**Test gate:** targeted. The full suite and the PostgreSQL tests are left to the CI of the pull request.

## Result

- The digest, the report facts and the turn facts store nothing when an erase removed a fact that their prompt showed.
- A discarded digest counts in the daily spend and runs one more time without the erased fact.
- The extension contract tells an add-on hook how to use the erase guard (issue 94).
- No migration and no new setting.

## Evidence

- `test_erase_of_a_shown_fact.py`: 65 passed. With the package code of `develop`, 31 of these tests fail.
- `test_extension_erase_contract.py`: 20 passed. The same hooks without the guard store the erased text.
- `test_erase_during_model_call.py`: 123 passed.
- `ruff check` and `mypy` pass.
- Each new guard has a mutant that makes a test fail.
- CI passed on 45e7115, with the PostgreSQL job.

## Review

The first review found that a decay of a shown subagent fact discarded the result without an erase. The last code commit fixes it. The second review approved the change.

Revision cycles: 1

## Known limits

- A row that committed before the erase keeps the text. Issue 110 holds the options, so issue 93 stays open.
- A report or a subagent run allows one paid attempt. A discard stores no facts for that run.
- A user purge can miss a row that an add-on hook stores while the purge runs. Issue 115 covers it.
- The cost of the second read was not measured on a large store.
