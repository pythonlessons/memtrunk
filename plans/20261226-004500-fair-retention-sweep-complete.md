# Completion report: the retention sweep gives each project a turn and goes on sooner

**Plan:** `20261226-001500-fair-retention-sweep-plan.md`
**Branch:** fix/fair-retention-sweep
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/256
**Issues:** 251, 244

Test gate: targeted, full suite left to the CI of the pull request.

## Result

1. **The projects wait in a line.** In the mode `active-days`, one retention sweep handles one user and project after another. Now each pair waits in a line, as the users with parked turns do. A pair leaves the line when the sweep takes it.
2. **A failed delete of one project no longer stops the others.** Before, it ended the sweep. After 5 failed pairs in a row the sweep takes no more pairs. The sweep raises the first error at its end.
3. **The parked turns get a part of each sweep.** With consolidation on, the normal expiry gets at most half of the rows and of the time first. Then the parked turns run. Then the normal expiry goes on with what is left. With no parked work, one project still gets the whole sweep.
4. **One read of the switches takes 4 statements and not 8**, for a user with an organization. Each delete transaction still reads the switches under its lock.
5. **A sweep that ends with work left goes on after 5 minutes.** This goes on while rows go, or until each one that waited had a turn. So early sweeps that delete nothing do not go on without end.

The same turns are deleted and archived as before. No migration, no new index and no new setting.

## The bounds

- Take a line of N pairs of user and project, and sweeps that each take at least m pairs, m at least 1. The cutoff read of each of these sweeps must return the pair. Then a sweep takes the pair within ceil(N / m) sweeps.
- A large backlog of one user in a line that does not fit in one sweep is gone after at most about `ceil(B / S) * ceil(N / m) * G`. B is the old rows of one project. S is the rows of one turn, at most 20,000. G is the time from one sweep to the next one, about 6 minutes while work is left. Before, G was about one hour.

## Measurement

PostgreSQL 16 on a CI machine. The two runs had different machines. The second one was slower: a pair that this change does not touch took 5.3 ms and not 3.9 ms.

| | Before | After |
|---|---|---|
| One pair where the sweep deletes nothing | 2 statements, 3.9 ms | 2 statements, 5.3 ms |
| One pair with 40 old turns that go | 8 statements, 11.1 ms | 8 statements, 14.6 ms |
| One user with 20 parked turns | 51 statements, 67.9 ms | 39 statements, 73.2 ms |
| Reads of the switches for that user, with no locks | 18 | 6 |

- Before the change, one sweep of 60 seconds handled about 15,000 pairs that delete nothing, or about 880 users with parked turns, on the faster machine. After the change, it handled about 11,000 such pairs or about 820 such users on the slower machine. These four numbers are calculated from the times above.
- The statements of a user fell by 24 %. The time of a user did not show it, because the second machine was slower by about one third.
- One sweep with 300 pairs and 100 users with parked turns took 9.8 seconds after the change.
- The measurement is not part of the pull request.

## Evidence

- The author took each new guard out of the code in a direct script on SQLite. The named test then failed. One guard has a test and no such proof: a failed read of the switches deletes nothing.
- The first CI run had two failures, both in tests. One new test counted the statements of its own clean-up. One new read of `session_memory` was not in the list of the readers. Both are corrected. The next run passed: 19,080 tests on each Python version and 512 on PostgreSQL.
- A test compares each answer of the new read of the switches with an answer that the test composes itself. It covers all 16 user flags, both choices of the user and of the admin, and 7 states of the organization. It does not cover each combination of these with each other.
- `ruff check` and `mypy` pass.

No local run of the tests was done. They are left to the CI, as the full suite is.

## Review

An independent reviewer read the change. The first verdict was NEEDS_REVISION with four major findings. No finding was a wrong delete. A new process did not order its lines at random. One failed read was only logged and did not count as a failed tick. Two guards had no test that fails without them. One sentence about the early sweeps was too strong. All are corrected. The reviewer also compared the old and the new read of the switches in 2,018 cases and found no difference. The pull request holds the verdict for the last commit.

Revision cycles: 1

Reflection rows written: 1

## Known limits

- The service keeps the lines in memory. A restart starts new ones in random order.
- The sweep holds up the enrichment while it runs. While early sweeps run, that is about 60 of each 360 seconds.
- The archive and the capture inbox get no early sweep.
- While the normal expiry has turns left in a session, the parked turns of that session wait for a later sweep. Without this rule, a small budget deleted other turns than a large one.
- A turn with no project can still take its project from an earlier turn when the normal expiry deletes the turn directly before it. This is as before, and issue 258 covers it.
- Nobody measured an install with more pairs than one sweep takes.
