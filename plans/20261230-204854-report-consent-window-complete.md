## Plan Complete: Respect the current consent period

The subagent turn facts backfill now skips reports from a previous consent period.

**Pull request:** https://github.com/pythonlessons/memtrunk/pull/303

**Phases Completed:** 1 of 1
1. Phase 1: Apply the report worker's consent boundary to the backfill. Independent review APPROVED.

**What changed**
- The backfill checks the report date and the consent stamp of the report before it loads sources.
- It skips a run when a remaining working turn, or its available capture, predates the current opt-in.
- It reads the source turns with one query for each ID chunk.
- Stored data is not deleted.

**Evidence for the Fixed entry.** The new tests ran against the unchanged code on `develop` at 2e3d3c78: 7 failed. With the change, 7 passed.

**Tests**
- Negative controls: 18 expected failures.
- Targeted memory tests: 4346 passed, 23 skipped.
- Ruff and mypy passed. The public surface guards passed.
- Live PostgreSQL tests and the full suite are left to CI.

**Version:** no bump.
