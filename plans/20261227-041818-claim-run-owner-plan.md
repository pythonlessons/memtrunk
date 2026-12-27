## Plan: Release only the claims of one consolidation run

A background run will claim jobs under its own identity. The release at the end of the run will free only those claims. A tick that runs beside it in the same process keeps its claim.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/271
**Worktree:** `.claude/worktrees/claim-run-owner`
**Branch:** fix/claim-run-owner

**Autonomy:** L3 (unattended policy `on`, `CLAUDE.md:25`)

**Assumptions**
- The claim column is an unbounded string, so a longer owner value needs no migration.
- The scheduled server tick and the `memory_consolidate` tool keep the process tag, because they release nothing.

**Success criteria**
- The release at the end of a background run frees only the claims of that run.
- A test runs two ticks in one process and keeps the claim of the second one.

**Phases**
1. **Phase 1: Give each release scope its own claim owner**
    - **Objective:** The claim owner of a run is the process tag plus a unique run part. The release frees that owner only.
    - **Risk:** MEDIUM
    - **Files-touched:**
        - `memory/memtrunk_memory/ingestion/item_progress.py` (143 lines)
        - `memory/memtrunk_memory/ingestion/consolidation.py` (2899 lines, must not grow)
        - `memory/memtrunk_memory/hooks_cli.py` (2129 lines, must not grow)
        - `memory/tests/test_claim_run.py` (new)
        - `CHANGELOG.md`
        - `memory/memtrunk_memory/shared/models.py` (comments only, added in implementation)
        - `memory/memtrunk_memory/repositories/consolidation_jobs.py` (one comment, added in implementation)
        - `memory/tests/test_claim_lease_races.py` (import of the tag, added in implementation)
        - `memory/tests/test_claim_owner.py` (import of the tag, added in implementation)
        - `memory/memtrunk_memory/repositories/consolidation_progress.py` (one docstring, added after review)
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Testing approach:** test-first, because the issue gives a reproducer.
    - **Acceptance criteria:**
        - A tick that runs beside a background run keeps its claim when the run releases. It then completes its job.
        - The release at the end of a background run frees the unfinished claims of that run.
        - Two release scopes that overlap do not free the claims of each other.
        - The `consolidate` hook with `--wait` on a local store still releases the claims of its own tick.
        - `CHECK:` in `memory/`: `MEMTRUNK_MEMORY_EXTENSIONS=off .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_claim_run.py`. `EXPECT:` exit status 0.
        - `CHECK:` in `memory/`: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`. `EXPECT:` exit status 0.
        - `CHECK:` in `memory/`: `.venv/bin/python -m mypy memtrunk_memory ../memtrunk_launcher`. `EXPECT:` exit status 0.
    - **Tests to Write:**
        - A second tick keeps its claim when the background run releases.
        - The background run frees its own unfinished claims.
        - Overlapping release scopes hold separate claims.
    - **Steps:**
        1. Write the failing tests. Run them against the current code.
        2. Add the run owner and the release scope next to the process tag.
        3. Claim under the owner of the current scope.
        4. Use the release scope in the background run.
        5. Add a `Fixed` entry under `## [Unreleased]`.

**Phase outcome**
- Phase 1: the phase review is APPROVED. Two minor points are fixed (one docstring, one changelog note).
- The selected test files passed with 2 processes. Ruff, mypy and the tracked-file guard passed.
- The selector left `consolidation_progress.py` uncovered. It has a docstring change only. The `memory` job of `ci.yml` tests it.
- Open: the final review, the MR and the merge.

**Risks/Followups**
- The `claimedBy` value of a background run gets a run part. Admin views show the longer value (`memory/memtrunk_memory/repositories/consolidation_views.py:74`).
