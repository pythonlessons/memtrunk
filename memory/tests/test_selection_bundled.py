"""The bundled weights file and the default rule of local selection, with the real registry.

Nothing here registers a stand-in pin or moves the package data directory, except the corrupt
copy case. Each test names the cache folder in a temporary directory and the local embedder in the
environment, so the result does not depend on the machine.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

import memtrunk_memory
from memtrunk_memory import __main__ as cli
from memtrunk_memory import hooks_cli
from memtrunk_memory.clients.local_embedder import LocalEmbedder
from memtrunk_memory.injection import local_selection as ls
from memtrunk_memory.shared import selection_artifact as art
from memtrunk_memory.shared.selection import NoSelection
from memtrunk_memory.shared.selection_health import selection_block
from memtrunk_memory.shared.settings import MemorySettings
from tests.selection_stub import install_model_cache, needs_numpy
from tests.service_support import ServiceFactory
from tests.settings_support import reset_settings_caches

DIGEST = "490ea04ba831bc980c4eed646ef6e026fae7c5ffc183e4976efc30efcc8c229e"
SIZE = 3535881
THRESHOLD = 7 / 27
DATA_FILE = Path(memtrunk_memory.__file__).parent / "selection_data" / f"{DIGEST}.json"

SHAPES: dict[str, tuple[int, ...]] = {
    "format": (),
    "threshold": (),
    "adapter.w": (147456,),
    "adapter.a": (),
    "adapter.b": (),
    "adapter.plattA": (),
    "adapter.plattB": (),
    "head.mean": (108,),
    "head.den": (108,),
    "head.W1u": (108, 64),
    "head.W1v": (108, 64),
    "head.b1u": (64,),
    "head.b1v": (64,),
    "head.W2u": (64, 32),
    "head.W2v": (64, 32),
    "head.b2u": (32,),
    "head.b2v": (32,),
    "head.wOut": (32,),
    "head.bOut": (),
    "head.alpha": (),
    "head.beta": (),
    "head.bias": (),
    "head.calA": (),
    "head.calB": (),
    "head.calBlend": (),
    "head.calX": (64,),
    "head.calY": (64,),
}
LARGE_ARRAYS = {
    "adapter.w": 147456,
    "head.W1u": 6912,
    "head.W1v": 6912,
    "head.W2u": 2048,
    "head.W2v": 2048,
}
NUMBER_COUNT = 165957
LINE_ON = "selection: on, artifact source: bundled"
LINE_NO_EMBEDDER = "selection: off, the local embedding model is not in use"
LINE_NO_MODEL = "selection: off, the local embedding model is not installed"
LINE_NO_NUMPY = "selection: off, numpy is not installed"
LINE_NO_FILE = "selection: off, the selection artifact is not installed"


@pytest.fixture(autouse=True)
def real_places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache = install_model_cache(tmp_path / "cache")
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(cache))
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    monkeypatch.delenv("MEMORY_LOCAL_SELECTION", raising=False)
    reset_settings_caches()
    return cache


def _setting(monkeypatch: pytest.MonkeyPatch, name: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    reset_settings_caches()


def _flatten(prefix: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: value}
    return {
        key: leaf
        for name, item in value.items()
        for key, leaf in _flatten(f"{prefix}.{name}" if prefix else name, item).items()
    }


def _shape(value: Any) -> tuple[int, ...]:
    if not isinstance(value, list):
        return ()
    shapes = {_shape(item) for item in value}
    assert len(shapes) == 1
    return (len(value), *shapes.pop())


def _numbers(value: Any) -> list[Any]:
    return [n for item in value for n in _numbers(item)] if isinstance(value, list) else [value]


def _parsed() -> dict[str, Any]:
    return _flatten("", json.loads(DATA_FILE.read_text()))


def test_the_registry_holds_exactly_the_one_pin() -> None:
    assert dict(art.SELECTION_ARTIFACTS) == {DIGEST: SIZE}


def test_the_file_in_the_package_matches_its_pin_and_stands_alone() -> None:
    data = DATA_FILE.read_bytes()
    assert (hashlib.sha256(data).hexdigest(), len(data)) == (DIGEST, SIZE)
    assert art.bundled_directory() == DATA_FILE.parent
    assert [path.name for path in DATA_FILE.parent.iterdir()] == [DATA_FILE.name]


def test_the_file_holds_numbers_and_nothing_else() -> None:
    numbers = [n for leaf in _parsed().values() for n in _numbers(leaf)]
    assert len(numbers) == NUMBER_COUNT
    assert all(type(n) in (int, float) for n in numbers)
    assert 0 < _parsed()["threshold"] < 1


def test_the_key_paths_and_shapes_are_the_declared_set() -> None:
    parsed = _parsed()
    assert {key: _shape(leaf) for key, leaf in parsed.items()} == SHAPES
    assert parsed["format"] == art.FORMAT


def test_only_five_arrays_hold_384_numbers_or_more() -> None:
    sizes = {key: len(_numbers(leaf)) for key, leaf in _parsed().items()}
    assert {key: size for key, size in sizes.items() if size >= 384} == LARGE_ARRAYS


@needs_numpy
def test_the_loader_reads_the_file_with_the_real_registry(real_places: Path) -> None:
    path = art.installed_artifact(real_places / "selection")
    assert path == DATA_FILE
    assert art.artifact_source(path) == "bundled"
    assert art.load_artifact(path).threshold == THRESHOLD
    assert hooks_cli.installed_selection_artifact() == DIGEST


@needs_numpy
def test_a_local_engine_with_the_local_embedder_has_selection_on_by_default() -> None:
    assert hooks_cli.selection_blocker() is None
    assert hooks_cli.local_selection_mode() == "on"
    hooks_cli._use_local_engine_selection()
    assert hooks_cli.get_memory_settings().memory_local_selection == "on"
    assert isinstance(ls.local_selection_provider(), ls.LocalSelectionProvider)
    assert hooks_cli._selection_status_lines() == [LINE_ON]


@needs_numpy
def test_the_raised_recall_defaults_keep_selection_on_by_default() -> None:
    hooks_cli.use_local_engine_recall_defaults()
    assert hooks_cli.get_memory_settings().memory_injection_max_chars == 24000
    assert hooks_cli.selection_blocker() is None
    assert hooks_cli.local_selection_mode() == "on"
    assert hooks_cli._selection_status_lines() == [LINE_ON]


@needs_numpy
@pytest.mark.parametrize("provider", ["none", "remote", "fake"])
def test_a_lexical_install_has_selection_off(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    _setting(monkeypatch, "MEMORY_EMBEDDING_PROVIDER", provider)
    assert hooks_cli.local_selection_mode() == "off"
    hooks_cli._use_local_engine_selection()
    assert hooks_cli.get_memory_settings().memory_local_selection == "off"
    assert isinstance(ls.local_selection_provider(), NoSelection)
    assert hooks_cli._selection_status_lines() == [LINE_NO_EMBEDDER]


def test_a_missing_numpy_turns_the_default_off_with_one_clear_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert hooks_cli.local_selection_mode() == "off"
    hooks_cli._use_local_engine_selection()
    assert isinstance(ls.local_selection_provider(), NoSelection)
    assert hooks_cli._selection_status_lines() == [LINE_NO_NUMPY]


def test_an_explicit_on_with_a_missing_numpy_stays_on_and_loads_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "numpy", None)
    _setting(monkeypatch, "MEMORY_LOCAL_SELECTION", "on")
    hooks_cli._use_local_engine_selection()
    hooks_cli._announce_selection_not_ready()
    assert isinstance(ls.local_selection_provider(), NoSelection)
    assert capsys.readouterr().err.strip() == (
        "memtrunk hook: MEMORY_LOCAL_SELECTION is on, but numpy is not installed, "
        "so recall runs without selection."
    )


@needs_numpy
def test_an_explicit_on_without_the_embedder_wins_and_the_hook_says_so_once(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _setting(monkeypatch, "MEMORY_EMBEDDING_PROVIDER", "none")
    _setting(monkeypatch, "MEMORY_LOCAL_SELECTION", "on")
    hooks_cli._use_local_engine_selection()
    assert hooks_cli.get_memory_settings().memory_local_selection == "on"
    hooks_cli._announce_selection_not_ready()
    assert capsys.readouterr().err.splitlines() == [
        "memtrunk hook: MEMORY_LOCAL_SELECTION is on, but the local embedding model is not in "
        "use, so recall runs without selection."
    ]
    assert hooks_cli._selection_status_lines() == [LINE_NO_EMBEDDER]


@needs_numpy
def test_an_explicit_off_wins_with_everything_present(monkeypatch: pytest.MonkeyPatch) -> None:
    _setting(monkeypatch, "MEMORY_LOCAL_SELECTION", "off")
    assert hooks_cli.selection_blocker() is None
    assert hooks_cli.local_selection_mode() == "off"
    hooks_cli._use_local_engine_selection()
    assert isinstance(ls.local_selection_provider(), NoSelection)
    assert hooks_cli._selection_status_lines() == []


@needs_numpy
def test_the_http_service_default_is_off_with_the_embedder_and_numpy_present() -> None:
    assert MemorySettings().memory_local_selection == "off"
    assert hooks_cli.get_memory_settings().memory_local_selection == "off"
    assert isinstance(ls.local_selection_provider(), NoSelection)


@needs_numpy
@pytest.mark.parametrize("damage", ["flip", "truncate", "empty"])
def test_a_corrupt_bundled_file_turns_the_default_off_without_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    folder = tmp_path / "package" / "selection_data"
    folder.mkdir(parents=True)
    copy = folder / DATA_FILE.name
    shutil.copyfile(DATA_FILE, copy)
    data = bytearray(copy.read_bytes())
    match damage:
        case "flip":
            data[100] ^= 1
        case "truncate":
            data = data[: len(data) // 2]
        case _:
            data = bytearray()
    copy.write_bytes(bytes(data))
    monkeypatch.setattr(art, "bundled_directory", lambda: folder)
    assert hooks_cli.local_selection_mode() == "off"
    hooks_cli._use_local_engine_selection()
    assert isinstance(ls.local_selection_provider(), NoSelection)
    assert hooks_cli._selection_status_lines() == [LINE_NO_FILE]
    _setting(monkeypatch, "MEMORY_LOCAL_SELECTION", "on")
    assert isinstance(ls.local_selection_provider(), NoSelection)


@needs_numpy
async def test_healthz_names_the_local_source_when_the_default_rule_is_on(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = await make_service()
    _setting(monkeypatch, "MEMORY_EMBEDDING_PROVIDER", "local")
    hooks_cli._use_local_engine_selection()
    block = (await client.get("/healthz")).json()["selection"]
    assert block == {
        "source": "local",
        "mode": "on",
        "artifact": {"sha256": DIGEST[:12], "ready": True},
    }
    assert len(block["artifact"]["sha256"]) == 12


@needs_numpy
async def test_healthz_names_no_source_for_a_lexical_install(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = await make_service()
    _setting(monkeypatch, "MEMORY_EMBEDDING_PROVIDER", "none")
    hooks_cli._use_local_engine_selection()
    block = (await client.get("/healthz")).json()["selection"]
    assert (block["source"], block["mode"]) == ("none", "off")
    assert block["artifact"] == {"sha256": DIGEST[:12], "ready": False}
    assert (await selection_block())["mode"] == "off"


@needs_numpy
def test_status_prints_one_line_for_on_and_for_each_reason_it_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert hooks_cli._selection_status_lines() == [LINE_ON]
    _setting(monkeypatch, "MEMORY_EMBEDDING_PROVIDER", "none")
    assert hooks_cli._selection_status_lines() == [LINE_NO_EMBEDDER]
    _setting(monkeypatch, "MEMORY_EMBEDDING_PROVIDER", "local")
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert hooks_cli._selection_status_lines() == [LINE_NO_NUMPY]


@needs_numpy
def test_memtrunk_status_prints_the_line_of_the_default_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'memory.db'}")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    monkeypatch.delenv("MEMTRUNK_MEMORY_URL", raising=False)
    event = {
        "session_id": "s1",
        "cwd": "/work/zorblax",
        "hook_event_name": "UserPromptSubmit",
        "prompt": "what did we decide about the zorblaxian flumph allocator?",
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
    _setting(monkeypatch, "MEMORY_EMBEDDING_PROVIDER", "none")
    with pytest.raises(SystemExit):
        cli.main(["hook", "recall"])
    capsys.readouterr()
    args = argparse.Namespace(data_dir=None, json=False, url=None, user_id="local", key=None)
    for provider, expected in (("none", LINE_NO_EMBEDDER), ("local", LINE_ON)):
        _setting(monkeypatch, "MEMORY_EMBEDDING_PROVIDER", provider)
        assert hooks_cli.run_status(args) == 0
        assert capsys.readouterr().out.splitlines()[-1] == expected


def test_the_default_rule_never_creates_the_model_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "no-cache-yet"
    _setting(monkeypatch, "MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(missing))
    hooks_cli.local_selection_mode()
    hooks_cli._use_local_engine_selection()
    hooks_cli._selection_status_lines()
    hooks_cli._announce_selection_not_ready()
    assert not missing.exists()


def _uncached_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache = tmp_path / "no-model-yet"
    _setting(monkeypatch, "MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(cache))
    return cache


@needs_numpy
def test_an_uncached_model_keeps_the_default_off_with_one_clear_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = _uncached_cache(tmp_path, monkeypatch)
    assert hooks_cli.selection_blocker() == "the local embedding model is not installed"
    assert hooks_cli.local_selection_mode() == "off"
    hooks_cli._use_local_engine_selection()
    assert isinstance(ls.local_selection_provider(), NoSelection)
    assert hooks_cli._selection_status_lines() == [LINE_NO_MODEL]
    assert not cache.exists()


@needs_numpy
async def test_healthz_shows_mode_off_for_an_uncached_model(
    make_service: ServiceFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = await make_service()
    _uncached_cache(tmp_path, monkeypatch)
    hooks_cli._use_local_engine_selection()
    block = (await client.get("/healthz")).json()["selection"]
    assert (block["source"], block["mode"]) == ("none", "off")


@needs_numpy
def test_an_explicit_on_with_an_uncached_model_adds_no_second_line_to_the_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _uncached_cache(tmp_path, monkeypatch)
    _setting(monkeypatch, "MEMORY_LOCAL_SELECTION", "on")
    hooks_cli._use_local_engine_selection()
    hooks_cli._announce_selection_not_ready()
    assert capsys.readouterr().err == ""
    assert hooks_cli._selection_status_lines() == [LINE_NO_MODEL]


def _default_on(monkeypatch: pytest.MonkeyPatch, embedder: LocalEmbedder) -> MemorySettings:
    monkeypatch.setattr(hooks_cli, "get_embedder", lambda: embedder)
    hooks_cli._use_local_engine_selection()
    settings = hooks_cli.get_memory_settings()
    assert settings.memory_local_selection == "on"
    return settings


@needs_numpy
def test_a_hook_that_finds_the_model_uncached_turns_a_default_selection_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _default_on(monkeypatch, LocalEmbedder(tmp_path / "gone"))
    hooks_cli._drop_uncached_model(announce=False)
    assert settings.memory_local_selection == "off"
    assert "memory_local_selection" not in settings.model_fields_set


@needs_numpy
async def test_a_hook_whose_model_fails_to_load_turns_a_default_selection_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    embedder = LocalEmbedder(tmp_path)

    def fail(text: str) -> list[float]:
        raise RuntimeError("the model does not load")

    monkeypatch.setattr(embedder, "embed_query", fail)
    settings = _default_on(monkeypatch, embedder)
    await hooks_cli._lexical_unless_ready(5.0)
    assert settings.memory_local_selection == "off"
    assert "memory_local_selection" not in settings.model_fields_set


@needs_numpy
async def test_a_dropped_model_keeps_an_explicit_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setting(monkeypatch, "MEMORY_LOCAL_SELECTION", "on")
    monkeypatch.setattr(hooks_cli, "get_embedder", lambda: LocalEmbedder(tmp_path / "gone"))
    hooks_cli._use_local_engine_selection()
    hooks_cli._drop_uncached_model(announce=False)
    settings = hooks_cli.get_memory_settings()
    assert settings.memory_local_selection == "on"
    assert "memory_local_selection" in settings.model_fields_set
