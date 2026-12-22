# Completion report: the here-string change in wheel_smoke.sh

**Issue:** https://github.com/pythonlessons/memtrunk/issues/47
**PR:** https://github.com/pythonlessons/memtrunk/pull/85

## Result

- Four checks in `scripts/wheel_smoke.sh` read a captured variable with a here-string.
- The service wait loop stores the status output first. A failed status command never counts as running.
- `shellcheck` reports nothing on the nine shell scripts.

## Proof

- `bash -n` passes on the script.
- With a large input and an early match, the old pipe failed falsely in every trial. The new form did not fail.
- The wheel install and dense smoke jobs of CI ran the script and passed.

## Review

An independent review approved the change. The owner authorized the merge of this protected path on the condition of an independent review and green CI.

## Test gate

Test gate: targeted (no test file names this script), full suite left to the PR pipeline.
