# Contributing to MemTrunk

Thank you for your interest in MemTrunk. This file explains how to set up the repository, which checks to run and which rules the test suite enforces. It is for anyone who sends a change to the repository.

When you contribute, you agree that the Apache License 2.0 covers your contribution. This is the same license as the repository.

## Contents

- [Branches](#branches)
- [Development setup](#development-setup)
- [Rules that the tests enforce](#rules-that-the-tests-enforce)
- [Documentation](#documentation)
- [Commit messages](#commit-messages)
- [Benchmarks](#benchmarks)
- [Pull requests](#pull-requests)
- [Releases](#releases)
- [Security](#security)

## Branches

- `develop` is the integration branch. Every pull request targets `develop`.
- `main` holds releases. Do not open a pull request against `main`.

Create your branch from `develop`.

## Development setup

The repository holds two independent services. Set up the service that you change.

You need [uv](https://docs.astral.sh/uv/). The commands below use Python 3.14. The package supports Python 3.12 and newer.

### Memory service

Run these commands in `memory/`:

```bash
uv venv --python 3.14 .venv
source .venv/bin/activate
uv pip install -c requirements-dev.lock -e ".[dev]"
uv pip install -e ../embedder --no-deps
uv pip install -e .. --no-deps
```

The last command installs the repository root. It provides the `memtrunk_benchmarks` package that one memory test imports.

Run the checks in `memory/`:

```bash
ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher
python -m mypy memtrunk_memory ../memtrunk_launcher
MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -n auto --dist=worksteal -p no:cacheprovider -q
```

CI sets `MEMTRUNK_MEMORY_EXTENSIONS=off` and uses all workers by default (`-n auto`).

### Embedder service

Run these commands in `embedder/`:

```bash
uv venv --python 3.14 .venv
source .venv/bin/activate
uv pip install -c requirements-dev.lock -e ".[dev]"
uv pip install ruff==0.17.5
```

The `dev` extra of the embedder does not include `ruff`, so the last command installs it. The version matches the one in `.github/workflows/ci.yml`. Change both places together.

Run the checks in `embedder/`:

```bash
ruff check embedder_service
python -m mypy --python-version 3.14 --ignore-missing-imports --check-untyped-defs --warn-unused-ignores --warn-redundant-casts embedder_service
python -m pytest -q
python scripts/audit_gate.py
```

The embedder tests use fake models. They download nothing.

## Rules that the tests enforce

- `memory/` stays self-contained. Nothing under `memory/` imports a module from outside its own directory tree. Nothing under `memory/` names a path outside it. `memory/tests/test_package_self_contained.py` checks both rules.
- Each Alembic history has exactly one head. Check it with `python -m alembic heads` from `memory/`. A merge that adds a second head fails the suite.
- Never rename a migration revision ID. Never change the parent of a revision that exists. Add a new revision instead.
- A new environment variable goes into `.env.example` with an empty value. Use `memory/.env.example` for a memory setting and the root `.env.example` for a Docker Compose variable. A test requires an empty value for every secret key.
- Secrets live in `.env` only. Never commit `.env` or a secret value.

### Repository root

Work from the repository root when you change the root package or the benchmarks:

```bash
uv venv --python 3.14 && source .venv/bin/activate
uv pip install -e .             # runtime only
uv pip install -e ".[dev]"       # with the test and lint tools
```

The root editable install also provides the `memtrunk_benchmarks` package. The test file
`memory/tests/test_public_benchmarks.py` imports it. A `memory/` checkout that you lift out on its
own skips that file. The component README of the memory service is [memory/README.md](memory/README.md).

## Documentation

- The root [README.md](README.md) is the short entry page. The detail lives in `docs/`. Start from the index [docs/README.md](docs/README.md).
- `docs/benchmarks.md` and the README files of the benchmark folders hold generated blocks between `results:begin` and `results:end` markers. `render_results.py` writes them from the committed runs. Never edit text between the markers by hand. Run `python benchmarks/locomo/scripts/render_results.py` or `python benchmarks/longmemeval/scripts/render_results.py` to write the blocks again. Add `--check` to see whether a block is out of date.
- `verify_results.py` in the same folders recomputes each number of a block from the committed rows.
- Tests pin some text. `memory/tests/test_gate_default_numbers.py` reads the root README and every page in `docs/`. It fails when a text says that the shipped default scores the numbers of the opt-in chat-history profile. It also pins the benchmark summary of the root README. It checks that every score-order figure names the packer order.
- The repository has no link checker yet. This is not decided yet. When you add or move a page, open every relative link of the changed files in the rendered page and check it.
- A new command, flag or environment variable needs a matching change in the page that describes it.

## Commit messages

Write commit messages in the [Conventional Commits](https://www.conventionalcommits.org/) format. Examples:

```text
fix(memory): reject an empty session id
docs: describe the hook install flags
```

## Benchmarks

Four smoke benchmarks run offline in seconds. They need no dataset, no network and no LLM. Run them from the repository root after an editable install of the root package:

```bash
python -m memtrunk_benchmarks.locomo_bench --smoke
python -m memtrunk_benchmarks.longmemeval_bench --smoke
python -m memtrunk_benchmarks.scale_bench --smoke
python -m memtrunk_benchmarks.qa_bench --benchmark locomo --smoke
```

See [memtrunk_benchmarks/README.md](memtrunk_benchmarks/README.md) for the full runs and the metric definitions.

## Pull requests

- Describe what changed and why.
- Add or update tests for every behavior change.
- Make sure the checks above pass.
- Fill in the pull request template.

## Releases

A release publishes the package `memtrunk` to PyPI. The workflow `.github/workflows/release.yml` does the upload. It uses PyPI Trusted Publishing, so the repository holds no PyPI token.

To make a release, a maintainer does these steps:

1. Open a pull request that sets `version` in `pyproject.toml`. In `CHANGELOG.md`, rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD`. Add an empty `## [Unreleased]` above it.
2. Merge the pull request to `develop`. Then promote `develop` to `main` with a pull request.
3. Optional dry run: run the workflow `Release` by hand on a branch that sets a pre-release version, such as `0.8.0rc1`. The workflow publishes to TestPyPI. TestPyPI also accepts each version once.
4. Create the tag `vX.Y.Z` on `main` and push it. The tag must equal `version` in `pyproject.toml`. The tagged commit must be on `main`.
5. Approve the deployment in the `pypi` environment. The workflow then uploads the files.
6. In a clean virtual environment, run `pip install memtrunk==X.Y.Z` and check that `memtrunk --help` works.

A published version is permanent. PyPI never accepts a deleted file again. To withdraw a bad release, yank it. Then publish a fixed version.

## Security

Do not report a vulnerability in a public issue. Follow [SECURITY.md](SECURITY.md).
