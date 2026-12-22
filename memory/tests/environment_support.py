"""A module of tests never sees the environment changes of an earlier module.

Benchmark code, such as ``isolated_environment``, writes into ``os.environ`` for the life of the
process. ``pytest.MonkeyPatch`` restores only the keys that it touched, so such a variable stays
in the pytest worker and reaches every later module that the worker runs.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True, scope="module")
def environment_is_restored_after_each_module() -> Iterator[None]:
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)
