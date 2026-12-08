"""The newest released heading of ``CHANGELOG.md`` is the ``version`` of ``pyproject.toml``.

A release changes both files in one pull request. This test fails when only one of them moves.
Before the first release the changelog has no released heading, and the test has nothing to check.

The files sit in the repository root beside ``memory/``. A ``memory/`` that is lifted out on its
own has no such files, so the test skips.
"""

from __future__ import annotations

import re
import tomllib

import pytest

from tests import locomo_benchmark_support as support

support.require_folder()

RELEASED_HEADING = re.compile(r"^## \[(\d+\.\d+\.\d+[^\]]*)\]", re.MULTILINE)


def test_the_newest_released_heading_is_the_package_version() -> None:
    pyproject = support.REPOSITORY / "pyproject.toml"
    changelog = support.REPOSITORY / "CHANGELOG.md"
    if not (pyproject.is_file() and changelog.is_file()):
        pytest.skip("the root files ship beside memory/, not in it")
    version = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    released = RELEASED_HEADING.findall(changelog.read_text(encoding="utf-8"))
    if not released:
        return
    assert released[0] == version
