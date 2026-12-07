"""The built wheel and the package data directory for the selection artifact.

The first test builds the wheel of ``memory/`` from a scratch copy of the tree, twice. The copy
leaves out the real bundled file. The first wheel has no artifact file and must hold none. The
second wheel has a stand-in file in the package data directory and must hold it. A subprocess then
imports the unpacked second wheel and finds the file through the lookup with a temporary registry.
The second test builds a wheel from a copy with the real bundled file and checks the file in the
wheel against the registry. The build needs ``uv`` and the build backend, which ``uv`` fetches or
finds in its cache.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from functools import partial
from pathlib import Path

import pytest

import memtrunk_memory
from memtrunk_memory import hooks_cli
from memtrunk_memory.shared.selection_artifact import SELECTION_ARTIFACTS
from tests.local_service_support import (
    capture,
    is_enriched,
    lag_first_enrichment,
    recall,
    service_env,
    start_service,
    wait_for,
)
from tests.selection_stub import STUB_THRESHOLD, needs_numpy, write_stub

_MEMORY_ROOT = Path(memtrunk_memory.__file__).resolve().parent.parent
_DATA_DIRECTORY = "memtrunk_memory/selection_data"

_PROBE = """
import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from memtrunk_memory.shared import selection_artifact as art

digest, size = sys.argv[2], int(sys.argv[3])
art.SELECTION_ARTIFACTS = {digest: size}
path = art.installed_artifact(Path(sys.argv[4]) / "selection")
print(json.dumps({
    "path": str(path),
    "source": art.artifact_source(path),
    "threshold": art.load_artifact(path).threshold,
}))
"""


def _scratch_tree(destination: Path, *, with_data: bool = False) -> Path:
    destination.mkdir(parents=True)
    skipped = ["__pycache__", "*.pyc", *([] if with_data else ["selection_data"])]
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(_MEMORY_ROOT / name, destination / name)
    shutil.copytree(
        _MEMORY_ROOT / "memtrunk_memory",
        destination / "memtrunk_memory",
        ignore=shutil.ignore_patterns(*skipped),
    )
    return destination


def _build(tree: Path, out: Path) -> Path:
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(out)],
        cwd=tree,
        check=True,
        capture_output=True,
        timeout=300,
    )
    (wheel,) = out.glob("*.whl")
    return wheel


def _data_entries(wheel: Path) -> list[str]:
    with zipfile.ZipFile(wheel) as archive:
        return [name for name in archive.namelist() if name.startswith(f"{_DATA_DIRECTORY}/")]


@needs_numpy
@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_the_wheel_ships_a_file_in_the_data_directory_and_the_lookup_finds_it(
    tmp_path: Path,
) -> None:
    empty_tree = _scratch_tree(tmp_path / "empty" / "src")
    assert not (empty_tree / "memtrunk_memory" / "selection_data").exists()
    assert _data_entries(_build(empty_tree, tmp_path / "empty" / "dist")) == []

    full_tree = _scratch_tree(tmp_path / "full" / "src")
    stub_path, digest, size = write_stub(full_tree / "memtrunk_memory" / "selection_data")
    wheel = _build(full_tree, tmp_path / "full" / "dist")
    assert _data_entries(wheel) == [f"{_DATA_DIRECTORY}/{stub_path.name}"]

    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(unpacked)
    cache = tmp_path / "cache"
    cache.mkdir()
    probe = subprocess.run(
        [sys.executable, "-I", "-c", _PROBE, str(unpacked), digest, str(size), str(cache)],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    found = json.loads(probe.stdout)
    assert Path(found["path"]) == unpacked / _DATA_DIRECTORY / stub_path.name
    assert found["source"] == "bundled"
    assert found["threshold"] == STUB_THRESHOLD
    assert list((cache / "selection").iterdir()) == [cache / "selection" / "verified.json"]


def test_the_source_tree_does_not_hide_the_data_directory_from_the_build() -> None:
    result = subprocess.run(
        ["git", "check-ignore", "-q", f"{_DATA_DIRECTORY}/{'0' * 64}.json"],
        cwd=_MEMORY_ROOT,
        capture_output=True,
        timeout=30,
    )
    if result.returncode == 128:
        pytest.skip("not a git checkout")
    assert result.returncode == 1


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_the_wheel_ships_the_registered_file_byte_for_byte(tmp_path: Path) -> None:
    ((digest, size),) = SELECTION_ARTIFACTS.items()
    wheel = _build(_scratch_tree(tmp_path / "src", with_data=True), tmp_path / "dist")
    assert _data_entries(wheel) == [f"{_DATA_DIRECTORY}/{digest}.json"]
    with zipfile.ZipFile(wheel) as archive:
        data = archive.read(f"{_DATA_DIRECTORY}/{digest}.json")
    assert (hashlib.sha256(data).hexdigest(), len(data)) == (digest, size)


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
@pytest.mark.skipif(sys.platform == "win32", reason="the service uses Unix sockets")
@pytest.mark.parametrize(
    "lag",
    [0.0, hooks_cli._RECALL_WAIT_FOR_DRAIN_SEC + 1.0],
    ids=["enrichment-at-once", "enrichment-after-the-recall-grace-time"],
)
def test_the_built_wheel_starts_the_warm_service_and_answers_a_recall(
    tmp_path: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch, lag: float
) -> None:
    """The service module and its wire module are in the wheel, and a service that runs from the
    unpacked wheel alone stores a turn and recalls it from a stub corpus."""
    wheel = _build(_scratch_tree(tmp_path / "src"), tmp_path / "dist")
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        archive.extractall(tmp_path / "unpacked")
    assert {
        "memtrunk_memory/local_service.py",
        "memtrunk_memory/local_service_wire.py",
        "memtrunk_memory/local_service_client.py",
    } <= names
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "unpacked"))
    env = service_env()
    probe = subprocess.run(
        [sys.executable, "-P", "-c", "import memtrunk_memory; print(memtrunk_memory.__file__)"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert Path(probe.stdout.strip()).resolve().is_relative_to((tmp_path / "unpacked").resolve())
    lagged = lag_first_enrichment(tmp_path / "plugin", lag) if lag else env
    running = start_service(data_dir, env=lagged)
    capture(running, "The quokka keeps a wheelsmoke ledger")
    assert wait_for(partial(is_enriched, data_dir, "wheelsmoke"), 60)
    assert "wheelsmoke" in recall(running, "quokka wheelsmoke")
