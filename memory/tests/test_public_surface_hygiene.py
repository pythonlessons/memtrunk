"""Guard that keeps internal references out of the tracked files of this repository.

The guard checks generic shapes only: an internal decision number, a home directory path, a
public IPv4 address, an internal directory name and a ``sibling-repository-link``. That last kind
is a web link to an issue or a pull request of another repository of the same owner. The guard
reads the tracked files through ``git ls-files`` and skips when no Git checkout of this repository
is present, for example in an installed wheel or in a copy of this file inside another repository.

If a four-part version number trips the guard, write the word "version" before it. If a
container home path trips the guard, use a path such as ``/srv/app`` instead.

This file and its copy in the other component's tests directory
(``embedder/tests/test_public_surface_hygiene.py`` and
``memory/tests/test_public_surface_hygiene.py``) must stay identical.
"""

from __future__ import annotations

import ipaddress
import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pytest

_OWN_TEST_DIRECTORIES = frozenset({PurePosixPath("memory/tests"), PurePosixPath("embedder/tests")})
_LOCK_FILES = frozenset(
    {"requirements.lock", "requirements-dev.lock", "uv.lock", "package-lock.json"}
)

_DECISION_NUMBER = "decision-number"
_HOME_PATH = "home-path"
_PUBLIC_IP = "public-ip"
_INTERNAL_DIRECTORY = "internal-directory"
_SIBLING_LINK = "sibling-repository-link"
_OWNER = "pythonlessons"
_REPOSITORY = "memtrunk"

_PATTERNS: dict[str, re.Pattern[str]] = {
    _DECISION_NUMBER: re.compile(r"\bADR-[0-9]+"),
    _HOME_PATH: re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/"),
    _INTERNAL_DIRECTORY: re.compile(
        r"(?<![\w-])(?:[.]project/|plans/[0-9]{4}-?[0-9]{2}-?[0-9]{2}-)"
    ),
    _SIBLING_LINK: re.compile(
        rf"github[.]com/{_OWNER}/(?!{_REPOSITORY}/)[A-Za-z0-9._-]+/(?:issues|pull)/[0-9]+",
        re.IGNORECASE,
    ),
}
_IPV4 = re.compile(r"(?<![\w.-])([0-9]{1,3}(?:[.][0-9]{1,3}){3})(?![\w-]|[.][0-9])")
_VERSION_CONTEXT = re.compile(r"(?:version|release|[<>=~!]=?)\s*$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Violation:
    path: str
    line: int
    kind: str
    match: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line} [{self.kind}] {self.match}"


def _is_public_ip(text: str, before: str) -> bool:
    if _VERSION_CONTEXT.search(before):
        return False
    try:
        return ipaddress.IPv4Address(text).is_global
    except ipaddress.AddressValueError:
        return False


def scan_text(text: str) -> list[tuple[int, str, str]]:
    """Return a (line, kind, match) tuple for every internal reference in the text."""
    found = [
        (text.count("\n", 0, hit.start()) + 1, kind, hit.group())
        for kind, pattern in _PATTERNS.items()
        for hit in pattern.finditer(text)
    ]
    found.extend(
        (text.count("\n", 0, hit.start()) + 1, _PUBLIC_IP, hit.group(1))
        for hit in _IPV4.finditer(text)
        if _is_public_ip(hit.group(1), text[max(0, hit.start() - 12) : hit.start()])
    )
    return sorted(found)


def scan_files(root: Path, names: Iterable[str]) -> list[Violation]:
    """Scan the named files under the root. Lock files and binary files are skipped."""
    violations = []
    for name in names:
        path = root / name
        if path.name in _LOCK_FILES or not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue
        violations.extend(
            Violation(name, line, kind, match)
            for line, kind, match in scan_text(data.decode("utf-8", errors="replace"))
        )
    return violations


def _git(directory: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(directory), *args], capture_output=True, check=False
        )
    except OSError:
        return None
    return done.stdout.decode() if done.returncode == 0 else None


def is_own_checkout(root: Path, here: Path) -> bool:
    """True when *here* is the tests directory of one component directly under *root*."""
    try:
        return PurePosixPath(here.relative_to(root).as_posix()) in _OWN_TEST_DIRECTORIES
    except ValueError:
        return False


def tracked_files() -> tuple[Path, list[str]] | None:
    """Return the checkout root and its tracked file names, or None outside this repository."""
    here = Path(__file__).resolve().parent
    if (top := _git(here, "rev-parse", "--show-toplevel")) is None:
        return None
    root = Path(top.strip()).resolve()
    if not is_own_checkout(root, here):
        return None
    if (listing := _git(root, "ls-files", "-z")) is None:
        return None
    return root, [name for name in listing.split("\0") if name]


def assert_no_violation(violations: list[Violation], kinds: frozenset[str]) -> None:
    found = [violation for violation in violations if violation.kind in kinds]
    assert not found, (
        f"{len(found)} internal reference(s) in the tracked files. Reword each one:\n"
        + "\n".join(f"  {violation}" for violation in found)
    )


@pytest.fixture(scope="module")
def tree_violations() -> list[Violation]:
    if (checkout := tracked_files()) is None:
        pytest.skip("no Git checkout: the guard reads the tracked files of the repository")
    root, names = checkout
    return scan_files(root, names)


def test_tree_has_no_internal_decision_number(tree_violations: list[Violation]) -> None:
    assert_no_violation(tree_violations, frozenset({_DECISION_NUMBER}))


def test_tree_has_no_home_path_or_public_ip(tree_violations: list[Violation]) -> None:
    assert_no_violation(tree_violations, frozenset({_HOME_PATH, _PUBLIC_IP}))


def test_tree_has_no_internal_directory_name(tree_violations: list[Violation]) -> None:
    assert_no_violation(tree_violations, frozenset({_INTERNAL_DIRECTORY}))


def test_tree_has_no_link_to_a_sibling_repository(tree_violations: list[Violation]) -> None:
    assert_no_violation(tree_violations, frozenset({_SIBLING_LINK}))


def _planted(kind: str) -> str:
    return {
        _DECISION_NUMBER: "see " + "ADR" + "-" + "123 for details",
        _HOME_PATH: "open " + "/".join(["", "Users", "someone", "notes.txt"]),
        _PUBLIC_IP: "host " + ".".join(["8", "8", "4", "4"]),
        _INTERNAL_DIRECTORY: "read " + "".join([".proj", "ect/"]) + "notes.md",
    }[kind]


def _link(owner: str, path: str) -> str:
    """Build a web link from parts, so the guard does not flag its own source."""
    return "https://git" + f"hub.com/{owner}/{path}"


@pytest.mark.parametrize(
    "kind", [_DECISION_NUMBER, _HOME_PATH, _PUBLIC_IP, _INTERNAL_DIRECTORY, "plans-file"]
)
def test_guard_detects_planted_violation(kind: str, tmp_path: Path) -> None:
    text = "plans/" + "20260101-" + "task.md" if kind == "plans-file" else _planted(kind)
    expected = _INTERNAL_DIRECTORY if kind == "plans-file" else kind
    (tmp_path / "planted.txt").write_text(f"first line\n{text}\n", encoding="utf-8")
    violations = scan_files(tmp_path, ["planted.txt"])
    assert [(v.path, v.line, v.kind) for v in violations] == [("planted.txt", 2, expected)]
    with pytest.raises(AssertionError, match="internal reference"):
        assert_no_violation(violations, frozenset({expected}))


@pytest.mark.parametrize(
    "link",
    [
        _link(_OWNER, "example-repository/issues/1"),
        _link(_OWNER, "example-repository/pull/2"),
        _link(_OWNER, _REPOSITORY + "-example/issues/3"),
        _link(_OWNER.upper(), "Example-Repository/Issues/4"),
    ],
)
def test_guard_detects_a_planted_sibling_link(link: str, tmp_path: Path) -> None:
    (tmp_path / "planted.txt").write_text(f"first line\nsee {link}\n", encoding="utf-8")
    violations = scan_files(tmp_path, ["planted.txt"])
    assert [(v.path, v.line, v.kind) for v in violations] == [("planted.txt", 2, _SIBLING_LINK)]
    with pytest.raises(AssertionError, match="internal reference"):
        assert_no_violation(violations, frozenset({_SIBLING_LINK}))


@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        ("memory/tests", True),
        ("embedder/tests", True),
        ("tests", False),
        ("vendor/memory/tests", False),
        ("memory/tests/nested", False),
    ],
)
def test_guard_scans_only_its_own_repository(relative: str, expected: bool, tmp_path: Path) -> None:
    assert is_own_checkout(tmp_path, tmp_path / relative) is expected


def test_guard_ignores_a_test_directory_outside_the_root(tmp_path: Path) -> None:
    assert not is_own_checkout(tmp_path / "one", tmp_path / "two" / "memory" / "tests")


def test_guard_skips_a_lock_file(tmp_path: Path) -> None:
    for name in ("uv.lock", "other.txt"):
        (tmp_path / name).write_text(_planted(_DECISION_NUMBER), encoding="utf-8")
    violations = scan_files(tmp_path, ["uv.lock", "other.txt"])
    assert [violation.path for violation in violations] == ["other.txt"]


@pytest.mark.parametrize(
    "text",
    [
        "listen on 127.0.0.1 or 0.0.0.0",
        "private range 10.0.0.1, 172.16.4.2 and 192.168.1.10",
        "documentation range 192.0.2.7, 198.51.100.9 and 203.0.113.5",
        "version 1.2.3.4 and pin==8.8.4.4 and v9.9.9.9 and 1.2.3.4.5",
        "the word ADR alone, and ADR-xyz, and a path such as plans/ or the project/ folder",
        "a /Users/ folder name or the /home/ folder without a user",
        "own issue " + _link(_OWNER, _REPOSITORY + "/issues/170"),
        "own pull " + _link(_OWNER.upper(), _REPOSITORY.upper() + "/pull/212"),
        "another owner " + _link("example-owner", "example-repository/issues/1"),
        "a longer owner " + _link(_OWNER + "-example", "example-repository/pull/2"),
        "a root link " + _link(_OWNER, "example-repository"),
    ],
)
def test_guard_accepts_public_shapes(text: str) -> None:
    assert scan_text(text) == []
