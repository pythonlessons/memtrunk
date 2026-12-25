# Completion report: stop the stub watcher of the launcher test

**Issue:** https://github.com/pythonlessons/memtrunk/issues/146
**PR:** https://github.com/pythonlessons/memtrunk/pull/163
**Branch:** test/stop-stub-watcher
**Autonomy:** L3 (unattended policy on)
**Risk:** LOW

## Result

The launcher test no longer leaves its stub spend watcher running.

## Root cause

- pytest can remove the `tmp_path` of a passed test, STOP file included, before the stub looks again.
- This happens with `tmp_path_retention_policy=failed`. The local test environment sets this value.
- The old loop waited for the STOP file only, so it never ended.

## Change

- `memory/tests/test_public_qa_shards.py`: the stub loop also ends when its own script is gone.
- `memory/tests/test_public_qa_shards.py`: `start_stub` runs inside the `try`.
- `CHANGELOG.md`: one entry under `## [Unreleased]`.

## Checks

Test gate: targeted (1 tests), full suite left to the MR pipeline

- Chosen test: `memory/tests/test_public_qa_shards.py`. It is the changed test file.
- The file passed with 2 workers: 178 passed, 1 skipped. No stub watcher stayed alive.
- `ruff check` and `mypy` passed.
- Negative control: the old loop left one watcher under `failed`.
- Phase review: APPROVED. Final review: APPROVED.

## Decisions

- The first fix killed the process group from a fixture. It needed unrelated edits in a file that must not grow.
- The final fix is smaller and signals no process.

## Limits

- No automated assertion checks that the stub exits. The test also passes with the old loop.
- If pytest is killed and keeps the folder, the stub stays until something removes the folder.

## Follow-ups

| Item | Issue | Dedupe key |
|---|---|---|
| A smoke launcher test can leave a stub shard supervisor running for minutes | https://github.com/pythonlessons/memtrunk/issues/164 | ghcp-dedupe-f65998600d62 |

## Lesson candidate (not saved, unattended run)

A stub process must not wait only for a marker file in `tmp_path`. pytest can remove the folder first.
