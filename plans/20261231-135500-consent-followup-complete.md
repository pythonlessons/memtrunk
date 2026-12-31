**Issue:** https://github.com/pythonlessons/memtrunk/issues/293

# Completion report: consent and removal gaps

Related issues: https://github.com/pythonlessons/memtrunk/issues/295 and https://github.com/pythonlessons/memtrunk/issues/296.
Pull request: https://github.com/pythonlessons/memtrunk/pull/307.

## Result

Pull request #302 had already fixed the three faults on `develop`. A second check found these gaps, and pull request #307 closes them.

- Live capture now stores no turn of a user with memory off, with auth on.
- A test now fails when the send check reads its two states in separate snapshots.
- The PostgreSQL cases of the principal mirror now run in CI. No workflow file changed.
- The upgrade notes say how to repair a user that an older version removed.

## Decisions

The maintainer delegated the open choices.

- **Capture with memory off (#293):** block it on the direct path and on the live path. A Deep memory forbid alone still allows capture. Stored turns stay.
- **Sweep after removal (#295):** keep a closed row for an admin Deep forbid. This erases no stored memory.
- **Project opt-out after removal (#296):** keep a closed row that holds the whole user. This deletes no turn and keeps no project name.
- **Older removals:** the operator finds and repairs them. The service does not repair or delete anything on its own.

## Tests

- `test_nearest_semantic_facts_pg.py` and `test_project_share_pg.py` on PostgreSQL 16: 98 passed, 0 skipped.
- Capture, consent and docs tests: 72 passed.
- Public surface guard: 31 passed.
- Each new guard has a test that fails without it.
- An independent review approved the change.
- Left to CI: the full suite.

## Known limits

- A caller that moves on after a 200 answer does not send a refused turn again.
- Live capture reads the memory state once for each batch. A switch that goes off after the read does not stop that write.
- A closed row also stops new live turns of projects that the user did not opt out of, until a new registration.
- Some PostgreSQL test files are still not in the CI list. One of them covers the capture cross-path check.
- No test fails without the row lock in the principal removal. The consent lock already serializes that path.
