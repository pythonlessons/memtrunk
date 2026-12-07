"""The two places of the selection artifact: the operator directory and the package data directory.

``bundled_directory`` is the one seam for the package data location. A test points it at a
temporary directory with ``monkeypatch``. A test registers the pins of its stand-in files itself,
so the real registry and the real bundled file stay out of these tests.
"""

from __future__ import annotations

import json
import os
import re
import socket
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import memtrunk_memory
from memtrunk_memory import hooks_cli
from memtrunk_memory.injection import local_selection as ls
from memtrunk_memory.shared import selection_artifact as art
from memtrunk_memory.shared.selection import NoSelection
from memtrunk_memory.shared.selection_scoring import SelectionError
from tests.selection_stub import STUB_THRESHOLD, install_model_cache, needs_numpy, write_stub
from tests.settings_support import reset_settings_caches

OFF_LINE = "selection: off, the selection artifact is not installed"


@dataclass(frozen=True)
class Places:
    cache: Path
    operator: Path
    bundled: Path


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Places:
    cache = install_model_cache(tmp_path / "cache")
    bundled = tmp_path / "package" / "selection_data"
    monkeypatch.setattr(art, "bundled_directory", lambda: bundled)
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(cache))
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    monkeypatch.delenv("MEMORY_LOCAL_SELECTION", raising=False)
    reset_settings_caches()
    return Places(cache, cache / "selection", bundled)


def register(monkeypatch: pytest.MonkeyPatch, *pins: tuple[str, int]) -> None:
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", dict(pins))


def stamp_of(places: Places) -> dict[str, Any]:
    return json.loads((places.operator / "verified.json").read_text())


def spy_on_loads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    opened: list[Path] = []
    real = ls.load_artifact

    def load(path: Path) -> Any:
        opened.append(path)
        return real(path)

    monkeypatch.setattr(ls, "load_artifact", load)
    monkeypatch.setenv("MEMORY_LOCAL_SELECTION", "on")
    reset_settings_caches()
    return opened


@needs_numpy
def test_a_bundled_file_loads_and_the_status_line_names_it(
    places: Places, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, digest, size = write_stub(places.bundled)
    register(monkeypatch, (digest, size))
    assert art.installed_artifact(places.operator) == path
    assert art.artifact_source(path) == "bundled"
    assert art.artifact_ready(str(places.cache))
    assert art.load_artifact(path).threshold == STUB_THRESHOLD
    assert hooks_cli.local_selection_mode() == "on"
    assert hooks_cli.installed_selection_artifact() == digest
    assert hooks_cli._selection_status_lines() == ["selection: on, artifact source: bundled"]
    opened = spy_on_loads(monkeypatch)
    assert isinstance(ls.local_selection_provider(), ls.LocalSelectionProvider)
    assert opened == [path]


@needs_numpy
def test_an_operator_file_wins_over_a_bundled_file_of_another_generation(
    places: Places, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, bundled_digest, bundled_size = write_stub(places.bundled, seed=7)
    operator_path, operator_digest, operator_size = write_stub(places.operator, seed=8)
    register(monkeypatch, (bundled_digest, bundled_size), (operator_digest, operator_size))
    assert art.installed_artifact(places.operator) == operator_path
    assert art.artifact_source(operator_path) == "operator file"
    assert hooks_cli.installed_selection_artifact() == operator_digest
    assert hooks_cli._selection_status_lines() == ["selection: on, artifact source: operator file"]
    opened = spy_on_loads(monkeypatch)
    assert isinstance(ls.local_selection_provider(), ls.LocalSelectionProvider)
    assert opened == [operator_path]


def test_a_bad_operator_file_does_not_hide_the_bundled_file_and_a_good_one_wins(
    places: Places, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundled_path, digest, size = write_stub(places.bundled)
    register(monkeypatch, (digest, size))
    places.operator.mkdir()
    operator_path = places.operator / bundled_path.name
    operator_path.write_bytes(b"x" * size)
    assert art.installed_artifact(places.operator) == bundled_path
    assert list(stamp_of(places)) == [f"bundled:{digest}"]
    write_stub(places.operator)
    assert art.installed_artifact(places.operator) == operator_path
    assert sorted(stamp_of(places)) == [f"bundled:{digest}", f"operator file:{digest}"]


def test_a_file_with_an_unregistered_hash_never_loads_from_either_place(
    places: Places, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [write_stub(folder)[0] for folder in (places.bundled, places.operator)]
    assert all(path.stem not in art.SELECTION_ARTIFACTS for path in paths)
    other = [("0" * 64, 10)]
    for pins in ([], other):
        register(monkeypatch, *pins)
        assert art.installed_artifact(places.operator) is None
        assert not art.artifact_ready(str(places.cache))
        assert hooks_cli.installed_selection_artifact() is None
        assert hooks_cli._selection_status_lines() == [OFF_LINE]
        assert isinstance(ls.local_selection_provider(), NoSelection)
        for path in paths:
            with pytest.raises(SelectionError, match="unregistered"):
                art.load_artifact(path)
    assert not (places.operator / "verified.json").exists()


@pytest.mark.parametrize("change", ["byte", "registered size"])
def test_a_bundled_file_that_differs_from_its_pin_is_refused(
    places: Places, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    path, digest, size = write_stub(places.bundled)
    if change == "byte":
        data = bytearray(path.read_bytes())
        data[100] ^= 1
        path.write_bytes(bytes(data))
        register(monkeypatch, (digest, size))
        expected = "unregistered"
    else:
        register(monkeypatch, (digest, size + 1))
        expected = "size"
    assert art.installed_artifact(places.operator) is None
    assert not art.artifact_ready(str(places.cache))
    with pytest.raises(SelectionError, match=expected):
        art.load_artifact(path)


def test_the_lookup_never_leaves_the_two_directories(
    places: Places, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    beside, digest, size = write_stub(places.bundled.parent)
    assert beside.parent != places.bundled
    copy_in_cache = places.cache / beside.name
    copy_in_cache.write_bytes(beside.read_bytes())
    register(monkeypatch, (digest, size))
    places.bundled.mkdir()
    assert art.installed_artifact(places.operator) is None
    outside = tmp_path / "outside.json"
    outside.write_bytes(b'{"format":1}')
    (places.bundled / f"{digest}.json").symlink_to(outside)
    assert art.installed_artifact(places.operator) is None
    assert not art.artifact_ready(str(places.cache))


def test_every_registered_hash_is_a_plain_file_stem() -> None:
    assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in art.SELECTION_ARTIFACTS)


@needs_numpy
def test_the_lookup_and_the_load_make_no_network_call(
    places: Places, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a network call")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    with pytest.raises(AssertionError, match="network"):
        socket.create_connection(("127.0.0.1", 9))
    with pytest.raises(AssertionError, match="network"):
        urllib.request.urlopen("http://127.0.0.1:9/")
    bundled_path, bundled_digest, bundled_size = write_stub(places.bundled, seed=7)
    register(monkeypatch, (bundled_digest, bundled_size))
    opened = spy_on_loads(monkeypatch)
    for _ in range(2):
        assert art.installed_artifact(places.operator) == bundled_path
        assert hooks_cli._selection_status_lines() == ["selection: on, artifact source: bundled"]
        assert art.load_artifact(bundled_path).threshold == STUB_THRESHOLD
    assert isinstance(ls.local_selection_provider(), ls.LocalSelectionProvider)
    assert opened == [bundled_path]


def test_a_registry_without_a_pin_loads_nothing_and_the_status_line_says_so(
    places: Places, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(monkeypatch)
    assert art.installed_artifact(places.operator) is None
    assert not art.artifact_ready(str(places.cache))
    assert hooks_cli.local_selection_mode() == "off"
    assert hooks_cli._selection_status_lines() == [OFF_LINE]
    assert isinstance(ls.local_selection_provider(), NoSelection)
    assert not places.operator.exists()


def test_the_package_data_directory_holds_exactly_the_registered_files() -> None:
    folder = art.bundled_directory()
    assert folder == Path(memtrunk_memory.__file__).parent / "selection_data"
    assert folder is not None
    assert {path.name for path in folder.iterdir()} == {
        f"{digest}.json" for digest in art.SELECTION_ARTIFACTS
    }


def test_the_package_data_directory_is_found_through_the_resources_of_the_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    def files(package: str) -> Path:
        asked.append(package)
        return tmp_path / "root"

    monkeypatch.setattr(art.resources, "files", files)
    assert art.bundled_directory() == tmp_path / "root" / "selection_data"
    assert asked == [memtrunk_memory.__name__]


def test_a_package_that_is_not_on_a_disk_has_no_bundled_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "package.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("memtrunk_memory/__init__.py", "")
    monkeypatch.setattr(art.resources, "files", lambda _: zipfile.Path(archive, "memtrunk_memory/"))
    assert art.bundled_directory() is None
    path, digest, size = write_stub(tmp_path / "cache" / "selection")
    register(monkeypatch, (digest, size))
    assert art.installed_artifact(path.parent) == path


def test_the_stamp_of_a_bundled_file_sits_in_the_cache_and_skips_the_next_hash(
    places: Places, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, digest, size = write_stub(places.bundled)
    register(monkeypatch, (digest, size))
    assert art.installed_artifact(places.operator) == path
    assert list(stamp_of(places)) == [f"bundled:{digest}"]
    assert [entry.name for entry in places.bundled.iterdir()] == [path.name]

    def refuse(_: Path) -> str:
        raise AssertionError("the stamp must skip the hash")

    monkeypatch.setattr(art, "_file_sha256", refuse)
    assert art.installed_artifact(places.operator) == path


def test_a_read_only_package_directory_gets_its_stamp_in_the_cache(
    places: Places, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, digest, size = write_stub(places.bundled)
    register(monkeypatch, (digest, size))
    places.bundled.chmod(0o555)
    try:
        assert art.installed_artifact(places.operator) == path
        assert [entry.name for entry in places.bundled.iterdir()] == [path.name]
    finally:
        places.bundled.chmod(0o755)
    assert list(stamp_of(places)) == [f"bundled:{digest}"]


def test_a_stamp_never_passes_a_changed_bundled_file(
    places: Places, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, digest, size = write_stub(places.bundled)
    register(monkeypatch, (digest, size))
    assert art.installed_artifact(places.operator) == path
    changed = bytearray(path.read_bytes())
    changed[100] ^= 1
    path.write_bytes(bytes(changed))
    os.utime(path, ns=(1, 1))
    assert art.installed_artifact(places.operator) is None
    assert stamp_of(places) == {}


def test_the_stamp_creates_the_cache_folder_only_below_an_existing_cache(
    places: Places, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, digest, size = write_stub(places.bundled)
    register(monkeypatch, (digest, size))
    missing = tmp_path / "no-cache" / "selection"
    assert art.installed_artifact(missing) == path
    assert not missing.parent.exists()
    assert not places.operator.exists()
    assert art.installed_artifact(places.operator) == path
    assert (places.operator / "verified.json").is_file()
