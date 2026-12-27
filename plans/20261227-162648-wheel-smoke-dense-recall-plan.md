## Plan: Keep the dense smoke independent of runner speed

The `recall` hook gives the local model a fixed 2 s load time. After that it runs lexical search and prints nothing. The dense stage asks a question that shares no word with the stored turn, so a slow load gives an empty recall. The dense stage will start the warm service and wait for it with deadlines.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/252
**Worktree:** `.claude/worktrees/wheel-smoke-dense-recall`
**Branch:** `fix/wheel-smoke-dense-recall`

**Autonomy:** L3 (unattended policy `on`, CLAUDE.md:25)

**Cause**
- `memory/memtrunk_memory/hooks_cli.py:141` sets the model wait of the `recall` hook. The value is a constant with no override.
- `memory/memtrunk_memory/hooks_cli.py:142` sets the model wait of the `capture-turn` hook.
- `docs/how-it-works.md:725` states the lexical fallback as a design choice.
- A forced load delay reproduced the CI output: no text on stdout or stderr, and exit status 0.
- The CI log gives no load time. The log timing points to the `recall` wait.

**Assumptions**
- The product behavior stays. This change does not add a setting to the package.
- The dense smoke no longer proves dense recall through a cold model load inside the hook process. The fixed wait makes that check depend on runner speed.
- `scripts/wheel_smoke.sh` is a protected path. The run opens a PR and does not merge it.

**Phases**
1. **Phase 1: Use the warm service in the dense stage**
    - **Objective:** The dense stage passes on a slow runner and still fails when dense recall is broken.
    - **Risk:** LOW
    - **Files-touched:**
        - `scripts/wheel_smoke.sh` (279 lines)
        - `CHANGELOG.md`
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The dense stage starts the warm service with the real model and waits for it with a deadline.
        - The service PID is recorded, so that the exit trap stops the service.
        - Each wait is a deadline poll. A timeout prints the last output and the service log, and the script fails.
        - With a forced model load delay above 4 s, the script of `develop` fails and the new script passes.
        - With dense search broken, the new script fails inside its deadline.
        - `CHECK: MEMTRUNK_SMOKE_DENSE=1 bash scripts/wheel_smoke.sh` (repository root). `EXPECT:` exit 0 and `WHEEL SMOKE OK: hybrid recall live`.
        - `CHECK: bash -n scripts/wheel_smoke.sh` (repository root). `EXPECT:` exit 0.
    - **Tests to Write:** none. The script is the test. The red controls above prove it.
    - **Steps:**
        1. Reproduce the failure with a forced load delay.
        2. Change the dense stage.
        3. Run the red controls and the gates.
        4. Add the changelog entry under `## [Unreleased]`.

**Phase outcome**
- Phase 1 is APPROVED. The dense stage uses the warm service and deadline polls.
- The same file got a fix for the recorded PID of the stub service stage.
- The poll also needs a live service and a recall that the service log shows. It rejects an error reply.
- The final review returned NEEDS_REVISION one time. The re-review is APPROVED.

**Risks/Followups**
- A user on a slow machine can get an empty recall with no message. The documents state this as a design choice.
- The service stage with the stub embedder can pass through the in-process path when the service does not answer (`scripts/wheel_smoke.sh`).
