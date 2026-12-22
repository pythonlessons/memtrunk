# Completion report: keep undigested turns and scrub derived rows

**Plan:** `20261222-140500-digest-turn-loss-plan.md`
**Branch:** fix/digest-turn-loss
**Test gate:** targeted. The full suite and the PostgreSQL tests are left to the CI of the pull request.

## Result

All three defects are real, and all three are fixed.

- The turns of a failed digest chunk stay in the working tier, and a later run digests them.
- A failed LLM chain no longer ends in an extractive digest that consumes the turns.
- Facts, decisions, procedures and the session roll-up get the same secret scrub as the digest text.

The review found one side effect of the first two fixes. More sessions now keep unread turns, and they could fill
the bounded enqueue scans. Both scans now skip a session whose job is not done.
`consolidation_work_due` now also counts a stale claim. A local run with no due work still opens the gates of its own projects when a job waits as `gate_off`.

## Evidence

- On a clean copy of `78762140`, 48 defect cases fail and 16 control cases pass.
- Before the last docstring edit in `hooks_cli.py`, 43 covering test files gave 4702 passed and 17 skipped.
- After that edit, the four new test files and the local consolidation, hook and erase tests gave 287 passed, exit 0.
- `ruff` and `mypy` pass.
- Each new guard has a mutant that makes a test fail.
- The erase check still reads every turn that the run loaded, after the last model call.

## Known limits

- A roll-up can replace a window digest that it did not read, when one of its own chunks fails.
- When the lookup of the summarizer chain fails, an extractive digest can still serve on the HTTP service.
- When the spend read of the fallback fails, an extractive digest can still serve a user with no stored digest summarizer.
- A dead job needs a manual requeue, and later turns of its session wait until then.
- Entity and relation names of the graph get no secret scrub.
