"""Check that ``pinned_day`` works with the launcher and without it."""

import sys
import time

import pytest


def test_the_pin_reaches_the_launcher(request: pytest.FixtureRequest):
    launcher = pytest.importorskip(
        "memtrunk_launcher", reason="the launcher ships beside memory/, not in it"
    )
    request.getfixturevalue("pinned_day")
    assert launcher.time is not time


def test_the_pin_works_without_the_launcher(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    # ``None`` in ``sys.modules`` makes the import fail, as in a job that does not install it.
    monkeypatch.setitem(sys.modules, "memtrunk_launcher", None)
    assert request.getfixturevalue("pinned_day")
