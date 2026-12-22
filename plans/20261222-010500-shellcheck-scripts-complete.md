# Completion report: shellcheck on the nine shell scripts

**Issue:** https://github.com/pythonlessons/memtrunk/issues/47

## Result

- `shellcheck` 0.12.0 reported one finding in the eight scripts outside `scripts/wheel_smoke.sh`. It was an unused loop counter in `memtrunk_benchmarks/run_qa.sh` (SC2034).
- It reported five findings in `scripts/wheel_smoke.sh` (SC2337). A pipe into `grep -q` can fail under `pipefail` when `grep` exits early.
- Both changes are in separate pull requests, because `scripts/wheel_smoke.sh` is a protected path.
- No script needed a disable line.

## Proof

- `shellcheck -x` on all nine scripts reports nothing after both changes.
- `bash -n` passes on each changed script.
- With a large input and an early match, the old pipe failed falsely in every trial. The new form did not fail.

## Review

An independent review approved both changes.

## Test gate

Test gate: targeted (17 test files that name one of the scripts), full suite left to the PR pipeline.

942 tests passed and 8 hit timeouts on a heavily loaded machine. Seven of them passed with longer subprocess limits. The shard launcher test passed alone, on this change and on the base branch.
