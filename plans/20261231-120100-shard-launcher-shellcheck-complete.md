# Completion report: `shellcheck` 0.9.0 finding in the shard launcher

`shellcheck` 0.9.0 and 0.12.0 now report nothing for `benchmarks/longmemeval/run_sharded.sh`. The script behaves as before.

## Finding

- SC2015 at line 148, with 0.9.0 only. It was false: `die` must run when one of the two range tests fails, and it did.

## Change

- The two range tests are in a brace group.
- `CHANGELOG.md` has one entry under Unreleased.

## Checks

- `shellcheck -x benchmarks/longmemeval/run_sharded.sh`: exit 0 with 0.9.0 and with 0.12.0. The base file gives exit 1 with 0.9.0.
- `pytest tests/test_public_qa_shards.py`: 179 passed, exit 0, with 0.9.0 on `PATH`.
- `pytest tests/test_merge_shards_partial.py`: 50 passed, exit 0.
- The tests that read `CHANGELOG.md`: 139 passed, exit 0.
- Old and new launcher gave the same exit status for 15 sets of shard numbers, with bash 3.2.
- A launcher copy without the range check fails the launcher refusal test.
- Full suite, `ruff` and `mypy`: left to CI. Bash 5: left to CI.

## Review

APPROVED by an independent review.

## Gaps in present tests (not changed here)

- No launcher test covers the lower bound. The refusal test passes without `-ge 1`.
- No launcher test covers a bad number after a good first number.
