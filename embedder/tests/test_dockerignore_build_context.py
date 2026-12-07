"""Guard for the embedder build context.

The image build copies the embedder directory into the image. A dev-tool cache in that directory
changes the layers of an unchanged embedder, so the deploy rebuilds and rolls it for no reason.
CI runs mypy, ruff and pytest in this directory, so the caches exist on the runner.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_DOCKERIGNORE = Path(__file__).resolve().parents[1] / ".dockerignore"


@pytest.mark.parametrize(
    "line",
    [
        ".venv/",
        "**/__pycache__/",
        "*.pyc",
        ".pytest_cache/",
        ".ruff_cache/",
        ".mypy_cache/",
        "*.egg-info/",
        "tests/",
    ],
)
def test_dockerignore_excludes_dev_files(line: str) -> None:
    lines = {entry.strip() for entry in _DOCKERIGNORE.read_text().splitlines()}

    assert line in lines, (
        f"embedder/.dockerignore has no `{line}` line. A dev-tool cache in the build context "
        "changes the image layers of an unchanged embedder."
    )
