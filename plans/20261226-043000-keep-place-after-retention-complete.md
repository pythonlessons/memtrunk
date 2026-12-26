# Completion report: a turn with no project keeps its project after retention

**Plan:** `20261226-040500-keep-place-after-retention-plan.md`
**Branch:** fix/keep-the-place-after-retention
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/260
**Issue:** 258

Test gate: targeted, full suite left to the CI of the pull request.

## Result

A turn with no project belongs to the nearest earlier turn of its session that has a project. Before, retention could delete that earlier turn. Then the turn passed to an older project, and a digest could read it there, also when its own project was switched off.

1. **Retention writes the project first.** Before a batch deletes a turn, it writes the project of that turn on each waiting turn with no project that belongs to it. The write and the delete are one transaction. A project delete uses the same rule since issue 151.
2. **A failure deletes nothing.** When the project cannot be read or written, the batch deletes nothing. While an erase of the user runs, a batch with such a turn deletes nothing, and a later sweep tries again.
3. **A digest keeps its place.** A digest row behind the deleted turn still places the later turn, and the batch writes nothing there.
4. **The parked turns no longer wait for the normal expiry of their session.** The new rule makes that rule needless, so its code is gone.

No migration, no new index and no new setting.

## What the written project changes

- The turn is then a turn of its project. Recall in that project finds it.
- **With project sharing, the members of the pool can recall it**, as each other turn of that project. Before, no recall of a project found it.
- In the mode `active-days`, its day counts for that project. So a turn can expire sooner or later than before.

## Cost

A batch with no such turn in its sessions makes one more statement. A test holds this for five cases.

## Evidence

- The author ran the new tests on SQLite with a direct script and not with pytest: 38 cases passed, 0 failed. The 29 cases of `test_sweep_scopes.py` passed too.
- Without the write, the tests of the issue fail. The author also changed the code in 15 places, one at a time. A test failed each time.
- One PostgreSQL case checks the order of the lock, the write and the delete, and that a batch deletes nothing during an erase. It is left to the CI.
- Two expected values of `test_the_same_turns_go_with_a_small_and_the_default_budget` changed, because the old values recorded the defect.
- `ruff check` and `mypy` pass.

No local run with pytest was done. The tests are left to the CI, as the full suite is.

## Review

The pull request holds the verdict for the last commit.

Revision cycles: 0

Reflection rows written: 0

## Known limits

- A turn with no project that memory stores after its earlier turn expired goes to the project before it. An example is a session that goes on after a pause that is longer than the retention.
- A turn that lost its earlier turn in an older version still has no project.
- A deadlock with the job that stamps agent reports is possible in a very narrow case. PostgreSQL then ends one of the two, and it runs again later.
- In the mode `calendar-days`, one statement serves all users. So a read that fails for one user stops that batch for all of them, until a later sweep.
- Two public delete functions of the package can move a turn in the same way. Issue 259 covers them.
