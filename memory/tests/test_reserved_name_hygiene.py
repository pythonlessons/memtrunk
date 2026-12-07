"""Guard that keeps a reserved database name out of the tracked files of this repository.

It reads each tracked text file, splits it into runs of ASCII letters and asks
``is_reserved_database_name`` about every window of a run, with the pairs that the package ships.
A failure names the file and the line only, so the report never repeats the name. The guard
skips when no Git checkout of this repository is present.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import pytest

from memtrunk_memory.shared import settings
from tests.test_public_surface_hygiene import tracked_files

_LETTER_RUN = re.compile(r"[A-Za-z]+")


@cache
def _is_reserved_window(window: str) -> bool:
    return settings.is_reserved_database_name(window)


def holds_reserved_window(text: str) -> bool:
    """True when a run of letters in the text holds a window that the helper accepts."""
    lengths = {length for length, _ in settings.RESERVED_DATABASE_PREFIXES}
    return any(
        _is_reserved_window(run[start : start + length])
        for run in {found.lower() for found in _LETTER_RUN.findall(text)}
        for length in lengths
        for start in range(len(run) - length + 1)
    )


def scan_files(root: Path, names: list[str]) -> list[str]:
    """Return ``path:line`` for each line that holds a reserved window. Binary files are skipped."""
    found = []
    for name in names:
        if not (path := root / name).is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue
        if not holds_reserved_window(text := data.decode("utf-8", errors="replace")):
            continue
        found.extend(
            f"{name}:{number}"
            for number, line in enumerate(text.splitlines(), 1)
            if holds_reserved_window(line)
        )
    return found


def test_tree_holds_no_reserved_database_name() -> None:
    if (checkout := tracked_files()) is None:
        pytest.skip("no Git checkout: the guard reads the tracked files of the repository")
    root, names = checkout
    assert names
    found = scan_files(root, names)
    assert not found, (
        f"{len(found)} reserved database name(s) in the tracked files. Reword each one:\n"
        + "\n".join(f"  {place}" for place in found)
    )


@pytest.fixture
def neutral_prefix(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(
        settings, "RESERVED_DATABASE_PREFIXES", ((8, hashlib.sha256(b"reserved").hexdigest()),)
    )
    _is_reserved_window.cache_clear()
    yield
    _is_reserved_window.cache_clear()


@pytest.mark.usefixtures("neutral_prefix")
@pytest.mark.parametrize(
    "text",
    ["a reserved b", "RESERVED", "ReSeRvEd_dev", "unreservedly", "x=reserved;", "reserved" * 3],
)
def test_guard_detects_a_planted_name(text: str, tmp_path: Path) -> None:
    (tmp_path / "planted.txt").write_text(f"first line\n{text}\n", encoding="utf-8")
    assert scan_files(tmp_path, ["planted.txt"]) == ["planted.txt:2"]


@pytest.mark.usefixtures("neutral_prefix")
def test_guard_accepts_other_text_and_skips_binary_files(tmp_path: Path) -> None:
    (tmp_path / "other.txt").write_text(
        "reserve d, res erved, reserve\nmemtrunk\n", encoding="utf-8"
    )
    (tmp_path / "binary.bin").write_bytes(b"\0reserved")
    assert scan_files(tmp_path, ["other.txt", "binary.bin", "missing.txt"]) == []
