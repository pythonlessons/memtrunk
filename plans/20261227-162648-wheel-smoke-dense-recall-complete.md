## Plan Complete: Keep the dense smoke independent of runner speed

The dense stage of the wheel smoke test now uses the warm service with deadline polls. A slow model load no longer fails it. The pull request is open, and the run does not merge it.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/252
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/289

**Cause**
- The `recall` hook gives the model a fixed 2 s load time (`memory/memtrunk_memory/hooks_cli.py:141`).
- After that time it runs lexical search and prints nothing (`docs/how-it-works.md:725`).
- The dense query shares no word with the stored turn, so the recall is empty.
- A forced load delay reproduced the CI output. The CI log gives no load time, so the CI path rests on log timing.

**Phases Completed:** 1 of 1
1. Phase 1: Use the warm service in the dense stage

**All Files Created/Modified:**
- `scripts/wheel_smoke.sh`
- `CHANGELOG.md`
- The plan file and this report in `plans/`

**Key changes:**
- The dense stage starts the warm service and waits for it with a deadline.
- The recall poll needs the turn, a live service and a finished recall in the service log. It rejects an error reply.
- The stub service stage records the PID of the service, not of a subshell.

**Test Coverage:**
- Total tests written: 0. The script is the test.
- `MEMTRUNK_SMOKE_DENSE=1 bash scripts/wheel_smoke.sh`: exit 0, `WHEEL SMOKE OK: hybrid recall live`.
- `bash -n scripts/wheel_smoke.sh`: exit 0.
- `python -m pytest -q tests/test_public_surface_hygiene.py` in `embedder/` (run with `--noconftest`): 31 passed, exit 0.
- Forced 8 s model load delay: the script of `develop` exit 1 with an empty recall, the new script exit 0.
- Dense search broken in the installed package: the new script exit 1.
- Error reply from the service: the new script exit 1.
- Service that exits during the poll: the script with the last added line exit 1.
- Did not run: `shellcheck` (not installed), bash 3.2 and macOS.
- Left to CI: the pytest suites of `.github/workflows/ci.yml`.

Test gate: targeted (0 tests), full suite left to the MR pipeline

- The selector finds no test for `scripts/wheel_smoke.sh` (exit 1, `UNCOVERED`).
- The job `wheel-dense` of `.github/workflows/ci.yml` runs on `pull_request` and runs the path: `run: bash scripts/wheel_smoke.sh`.
- The final review checked this quote.

**Fixed entry evidence**
- `git show origin/develop:scripts/wheel_smoke.sh` shows one `recall` at line 260 and the failure message at line 263.
- CI run 51837545009 shows that failure with an empty output.

**Protected path**
- `protected-paths.py check` gave exit 1 with `scripts/wheel_smoke.sh`. The owner merges the pull request.

**Coverage change**
- The dense stage no longer proves dense recall or capture through a cold model load inside the hook process.

Revision cycles: 1

Reflection rows written: 1

**Lesson candidates (not written in an unattended run)**
- A check that needs the local model must use the warm service, because the model waits of the hooks are fixed.
- A check that a service answered needs one control for each fallback path of the client. An error reply is one path.

**Skill candidate:** none.

**Stays on this machine**
- The task worktree stays, because the pull request is open.
- One reflection row stays in the queue for `/improve`.

**Follow-ups:**

**For the owner:**
- A late model gives an empty recall with no message (`docs/how-it-works.md:725`). Recommendation: print one line on stderr for a late model, because a silent empty recall is hard to find.

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A late model gives an empty recall with no message | decision | LOW | owner | `docs/how-it-works.md:725` | `docs/how-it-works.md:725` | not filed: low risk |
| The dense stage no longer covers a cold model load in the hook process | debt | LOW | guarded | `scripts/wheel_smoke.sh:245` | `scripts/wheel_smoke.sh:245` | not filed: low risk |
| The stub service stage can pass through the hook process when the service does not answer | debt | LOW | guarded | `scripts/wheel_smoke.sh:158` | `scripts/wheel_smoke.sh:158` | not filed: low risk |
| The wait for the stopped service has no deadline | debt | LOW | guarded | `scripts/wheel_smoke.sh:304` | `scripts/wheel_smoke.sh:304` | not filed: low risk |
| The stub service stage recorded the PID of a subshell | bug | LOW | guarded | `scripts/wheel_smoke.sh:171` | `scripts/wheel_smoke.sh:171` | fixed in this run |
| The dense stage passed with a service that gave error replies or stopped | bug | LOW | guarded | `scripts/wheel_smoke.sh:289` | `scripts/wheel_smoke.sh:289` | fixed in this run |
| Framework gap: reviewer-rejection in skills/negative-control-testing/SKILL.md | debt | LOW | guarded | `skills/negative-control-testing/SKILL.md:1` | `skills/negative-control-testing/SKILL.md:1` | not filed: low risk |
