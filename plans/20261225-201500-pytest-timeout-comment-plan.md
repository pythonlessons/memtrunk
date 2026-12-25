# Plan: correct the comment on the global pytest time limit

**Issue:** https://github.com/pythonlessons/memtrunk/issues/238

**Autonomy:** L3 (unattended policy `on`, CLAUDE.md:20)
**Worktree:** `.claude/worktrees/pytest-timeout-comment`
**Branch:** `docs/pytest-timeout-comment`
**Issue labels:** `risk:LOW`, `autonomy:guarded`

## Finding

The comment at `memory/pyproject.toml:57` says that a hung test fails in 120 seconds or less. This is not true for all tests.

- `memory/tests/conftest.py` gives 300 seconds to each test of a benchmark subprocess module that has no marker.
- Some test files set a `timeout` marker of 300 or 600 seconds.

## Phase 1: correct the comment

- **Risk:** LOW
- **Files-touched:**
  - `memory/pyproject.toml`
  - `CHANGELOG.md`
- **Parallel-safe:** yes
- **Leaves system working:** YES
- **Acceptance criteria:**
  - The comment states that a marker or `tests/conftest.py` can raise the limit.
    - `CHECK:` `grep -B3 -n '^timeout = 120' memory/pyproject.toml`
    - `EXPECT:` comment lines that name a `timeout` marker and `tests/conftest.py`.
  - The limit value does not change.
    - `CHECK:` `python3 -I -c "import tomllib; print(tomllib.load(open('memory/pyproject.toml','rb'))['tool']['pytest']['ini_options']['timeout'])"`
    - `EXPECT:` `120`
  - `CHANGELOG.md` has one new entry under `## [Unreleased]`.

## Merge

`memory/pyproject.toml` matches the protected glob `pyproject.toml`. The run opens a PR and does not merge it.

## Out of scope

All other findings. No code or test changes.
