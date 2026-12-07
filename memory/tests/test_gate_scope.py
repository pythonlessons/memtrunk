"""Which directories the local engine may open a Deep gate for."""

from __future__ import annotations

from pathlib import Path

import pytest

from memtrunk_memory.shared.gate_scope import gate_refusal


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = (tmp_path / "home").resolve()
    (home / "project").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    return home


@pytest.mark.parametrize(
    "project",
    [
        "/",
        "/tmp",
        "/srv",
        "/opt",
        "/Volumes",
        "/usr",
        "/private/tmp",
        "/var/tmp",
        "/private/var/tmp",
        "/Volumes/disk",
        "/mnt/disk",
        "/media/disk",
        "/TMP/",
        "/tmp/.",
        "",
        "bad\x00nul",
        "/tmp/bad\x00nul",
    ],
)
def test_a_broad_or_invalid_path_gets_no_gate(project: str) -> None:
    assert gate_refusal(project)


@pytest.mark.parametrize(
    "project",
    ["/tmp/x", "/srv/app", "/opt/tool/src", "/Volumes/disk/project", "/mnt/disk/project"],
)
def test_a_project_inside_a_broad_folder_gets_a_gate(project: str) -> None:
    assert gate_refusal(project) is None


def test_the_home_directory_and_its_parents_get_no_gate_and_a_project_below_it_does(
    home: Path,
) -> None:
    for broad in (home, f"{home}/", f"{home}/project/..", home.parent, home.parent.parent):
        assert gate_refusal(str(broad))
    assert gate_refusal(str(home / "project")) is None


def test_a_project_must_lie_below_the_directory_it_is_limited_to(home: Path) -> None:
    root = home / "project"
    assert gate_refusal(str(root / "sub"), under=root) is None
    assert gate_refusal(str(root), under=root) is None
    assert gate_refusal(str(home / "other"), under=root)
    assert gate_refusal("bad\x00nul", under=root)
