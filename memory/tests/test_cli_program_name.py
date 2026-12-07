"""The help text names the program as the user started it."""

from __future__ import annotations

import sys

import pytest

from memtrunk_memory import __main__ as cli


@pytest.mark.parametrize(
    ("argv0", "prog"),
    [
        ("/venv/bin/memtrunk", "memtrunk"),
        ("/venv/bin/memtrunk-memory", "memtrunk-memory"),
        ("/venv/lib/memtrunk_memory/__main__.py", "memtrunk-memory"),
    ],
)
def test_help_names_the_program_by_its_entry_point(
    monkeypatch: pytest.MonkeyPatch, argv0: str, prog: str
) -> None:
    monkeypatch.setattr(sys, "argv", [argv0])
    assert cli._parser().format_usage().startswith(f"usage: {prog} ")
