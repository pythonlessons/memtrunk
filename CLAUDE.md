# memtrunk

Self-hosted long-term memory for coding agents. Two services: `memory/` (package `memtrunk_memory`) and
`embedder/` (package `embedder_service`). The root holds `memtrunk_launcher/`, `memtrunk_benchmarks/` and
`benchmarks/`. CONTRIBUTING.md lists the rules that the tests enforce and the setup commands.

## Run and test

- In `memory/`: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`,
  `python -m mypy memtrunk_memory ../memtrunk_launcher`,
  `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -n auto --dist=worksteal -p no:cacheprovider -q`.
- In `embedder/`: `ruff check embedder_service`, `python -m pytest -q`.
- Before each push, add new files to git. Then run the guard in `embedder/`:
  `python -m pytest -q tests/test_public_surface_hygiene.py`. Do this also for a push that carries only a
  plan or a report. The guard checks the tracked files of the whole repository, `plans/` files included.
  An untracked file passes. The targeted test selection does not add this test for a plan, report or doc
  change.

## Git workflow

- **Integration branch (PR base):** `develop`. Branch off `origin/develop`. Never open a PR against `main`.
- **Release / production branch:** `main`. A pushed tag `v*` publishes the package to PyPI. Agents never tag.
- **Merge policy:** `auto`
  A session merges its own PR into `develop` after CI passes and the host reports the PR mergeable. It never merges into `main` and never tags.
- **Unattended policy:** `on`
  An unattended agent run may start on an issue in this repo. The run may merge its own PR when the risk is LOW or MEDIUM, no protected path changed, CI passes and the final review approves. Otherwise the run opens a PR and stops.
- **Unattended protected paths:** `+.github/**`, `+.gitleaks.toml`, `+SECURITY.md`, `+LICENSE`, `+NOTICE`, `+scripts/wheel_smoke.sh`, `+**/alembic/**`, `+alembic.ini`
- **Test gate:** `targeted`
  CI runs the full suite on every PR. A local run covers only the tests that cover the diff. Test paths are relative to `memory/` or `embedder/`.
- **Changelog:** `file`
  Add an entry under `## [Unreleased]` in `CHANGELOG.md`. Release PRs, version bumps and tags stay with the owner.
- **CI/CD:** `.github/workflows/ci.yml` runs on every pull request. `release.yml` publishes on a tag and never runs from an agent.
- **Host:** GitHub. Open PRs with `gh pr create --base develop`.
