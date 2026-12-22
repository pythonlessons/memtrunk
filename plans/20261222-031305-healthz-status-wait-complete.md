**Issue:** https://github.com/pythonlessons/memtrunk/issues/66

# Completion report: selection health tests survive a slow status thread

- PR: https://github.com/pythonlessons/memtrunk/pull/72
- Branch: `test/healthz-status-wait`
- Test gate: targeted (1 tests), full suite left to the MR pipeline. The chosen test is `memory/tests/test_healthz_selection.py`. The reason is that only this test file and `CHANGELOG.md` changed besides plan files.

## Result

- Tests that expect a status now set a generous limit.
- The hung provider test waits for an entered event. It raises the limit before the recovery call.
- All 46 tests of the file pass with a 250 ms delay on the status thread.
- No production code changed.
- The file went from 656 to 653 lines.

## Resume

- A first run stopped from outside and left uncommitted edits. This run continued the same branch and worktree.
- The old edits failed when every pool work item was delayed. This run fixed the hung provider test and the slow case.

## Checks

| Check | Result |
|---|---|
| File tests without a delay | 46 passed |
| 250 ms slow call, late thread start, second call only, every work item | 46 passed in each mode |
| Base file with the slow call or the late start | 8 failed in each mode |
| `_inflight` guard removed | the hung provider test fails |
| `ruff check`, `ruff format --check`, `mypy` | clean |
| Protected-path check | no match before the push |
| Phase review and final review | APPROVED |

## Limits

- A thread delay of 1 s or more can still fail the hung, slow or endless test.
- The local `ruff` version is 0.17.2. CI installs 0.17.5.

## Merge

- One `CHANGELOG.md` conflict came from another merged PR. Both entries stay.
- The PR is open and is not merged.
- The CI job `embedder` failed at its audit step. It reports `pillow 13.0.0 CVE-2026-137940 (fix: none)`.
- This change touches no file in `embedder/`. All other CI checks passed.
- Issue https://github.com/pythonlessons/memtrunk/issues/71 already records the failure. It needs an owner decision.
- After that fix reaches `develop`, merge `develop` into the branch. Then CI must pass before a merge.

## Follow-ups

| Title | Type | Autonomy | Issue | Dedupe key |
|---|---|---|---|---|
| No test pins the health status time limit of 0.2 s | debt | guarded | https://github.com/pythonlessons/memtrunk/issues/73 | ghcp-dedupe-7235ad9c05b0 |
| Hung status test catches a removed in-flight guard only by a cancel error | debt | guarded | https://github.com/pythonlessons/memtrunk/issues/74 | ghcp-dedupe-c201cf7b98ce |

## Lessons candidates

- None. No skill candidate.
