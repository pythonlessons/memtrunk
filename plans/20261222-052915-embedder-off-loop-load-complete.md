## Complete: Embedder bearer check and off-loop model load

**Issue:** https://github.com/pythonlessons/memtrunk/issues/67
**Batch:** https://github.com/pythonlessons/memtrunk/issues/67, https://github.com/pythonlessons/memtrunk/issues/65
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/76
**Branch:** fix/embedder-off-loop-load
**Autonomy:** L3 (unattended policy on, CLAUDE.md:20). Batch risk MEDIUM, batch autonomy guarded.

Both issues are resolved. The merge follows only when every CI check passes.

## Changes

- A bearer value with non-ASCII characters now gets `401`. Before, it got `500` with a traceback.
- `/healthz`, `/embed` and `/metrics` no longer load the embedding model on the event loop. One shared background load serves them.
- While a load runs, `/healthz` answers `degraded` with `embedder: false`.
- The metrics registry moved to `embedder/embedder_service/prometheus.py`. This is a pure move.
- No version bump. The `CHANGELOG.md` entry is under `## [Unreleased]`.

## Reviews

An earlier run was interrupted. This run resumed its worktree and did not trust its results.

| Phase | Verdict |
|---|---|
| 1, pure move | APPROVED on a fresh full review |
| 2, bearer check | APPROVED on a fresh full review |
| 3, off-loop load | NEEDS_REVISION for one flaky test, then APPROVED |
| Final integrated diff | APPROVED, one MINOR test gap |

## Gates

Test gate: full (fallback: uncovered file `embedder/embedder_service/prometheus.py`)

- `embedder/` on the final merged tree: 344 passed, 5 skipped. Ruff and mypy pass.
- `memory/`: ruff and mypy pass.
- `memory/` tests, first run: 12293 passed, 211 skipped, 18 failed and 85 errors. The machine load was very high.
- Nearly all of those were time limits of `pytest-timeout` or of the hook recall.
- Rerun of the affected files at low parallelism: every test passed. Three batches covered them.
- Other pull requests merged during this run, so the branch synced with the base several times.
- One sync had a `CHANGELOG.md` conflict of top entries. The other syncs were clean.
- After the first full run, later syncs did not repeat the full `memory/` suite locally. This differs from the sync rule.
- The embedder suite ran locally after each later sync. Some affected `memory/` tests ran only in the pipeline.
- The pipeline ran the full suite on the pull request before the merge.

## Follow-ups

| Item | Issue | Autonomy | Dedupe key |
|---|---|---|---|
| Non-ASCII configured token gives no warning | https://github.com/pythonlessons/memtrunk/issues/77 | guarded | ghcp-dedupe-659f63276b5f |
| Gateway bearer check differs for non-ASCII values | https://github.com/pythonlessons/memtrunk/issues/78 | guarded | ghcp-dedupe-755be951ba89 |
| `/healthz` does not tell a running load from a failed one | https://github.com/pythonlessons/memtrunk/issues/79 | guarded | ghcp-dedupe-fcdf988a9634 |
| Model load shares the default executor | https://github.com/pythonlessons/memtrunk/issues/80 | guarded | ghcp-dedupe-c91f74b0ebdf |
| Log queues written from worker threads | https://github.com/pythonlessons/memtrunk/issues/81 | guarded | ghcp-dedupe-120fbb226ea3 |
| No test that a refused request starts no load | https://github.com/pythonlessons/memtrunk/issues/82 | guarded | ghcp-dedupe-fa6802b4ba5d |
| Memory benchmark fixture runs close to the test limit | https://github.com/pythonlessons/memtrunk/issues/83 | guarded | ghcp-dedupe-e539ad72b6e4 |
| Framework gap in the testing skill | https://github.com/pythonlessons/ghcp-agent/issues/481 | guarded | ghcp-dedupe-82da9b5c5ac9 |

## Notes

- Lesson candidate (not written, unattended run): a stub call signal does not show that a background task ended. Run new concurrency tests under CPU load.
- Skill candidate: none.
- The first CI run failed the embedder hygiene test on two path names in these plan files. This commit rewords them.
- Knowledge base: nothing to update. The project has no project knowledge folder.
