"""The ``selection`` block of ``GET /healthz``: who holds the seat, and nothing more.

``/healthz`` has no auth and an operator probes it every few seconds. These tests pin the three
``source`` values, the sanitiser for the optional extension report, the old keys, and the rule that
the probe reads no artifact bytes and waits on nothing in the usual cases.
"""

from __future__ import annotations

import asyncio
import builtins
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory import __version__
from memtrunk_memory.injection import local_selection as ls
from memtrunk_memory.shared import extensions, selection_health
from memtrunk_memory.shared import selection_artifact as art
from memtrunk_memory.shared import selection_scoring as scoring
from memtrunk_memory.shared.platform.vector_type import VECTOR_DIM
from memtrunk_memory.shared.selection import NoSelection
from memtrunk_memory.shared.selection_health import (
    MAX_STATUS_KEYS,
    sanitize_status,
    selection_block,
)
from tests.selection_stub import needs_numpy, write_stub
from tests.service_support import TOKEN, ServiceFactory
from tests.settings_support import reset_settings_caches
from tests.test_local_selection import _install, _knob

_OLD_KEYS = [
    "status",
    "role",
    "version",
    "llmEndpointConfigured",
    "warnings",
    "embedderDim",
    "workers",
]


@pytest.fixture(autouse=True)
def stand_in_places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide the real bundled file and the home cache. ``tests/test_selection_bundled.py`` covers them.
    Also set a generous status limit, so a slow status thread loses no report."""
    monkeypatch.setattr(selection_health, "STATUS_TIMEOUT_S", 30.0)
    monkeypatch.setattr(art, "bundled_directory", lambda: tmp_path / "no-package-data")
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(tmp_path / "no-cache"))
    reset_settings_caches()


class _Bare:
    """A provider that holds the seat and has no ``status()``."""


class _Reporting:
    """A provider that answers at once, or with ``held`` only after the test sets ``gate``. A hang
    guard of 30 s ends the hold too. ``entered`` is set when a call starts."""

    def __init__(self, result: Any = None, *, error: Exception | None = None, held: bool = False):
        self.result, self.error, self.calls = result, error, 0
        self.gate, self.entered = threading.Event(), threading.Event()
        if not held:
            self.gate.set()

    def status(self) -> Any:
        self.calls += 1
        self.entered.set()
        self.gate.wait(30)
        if self.error is not None:
            raise self.error
        return self.result


class _Endless(dict):
    """A mapping whose ``items()`` yields invalid entries until told to stop. A hang guard of 30 s
    ends it too. ``ended`` is set when the iteration ends."""

    def __init__(self) -> None:
        super().__init__()
        self.stop, self.ended = threading.Event(), threading.Event()

    def items(self):
        end = time.monotonic() + 30
        try:
            while not self.stop.is_set() and time.monotonic() < end:
                yield "bad-key", 1
        finally:
            self.ended.set()


class _HostileMapping(dict):
    def items(self):
        raise RuntimeError("hostile mapping")


def _hold_seat(monkeypatch: pytest.MonkeyPatch, provider: Any = None) -> None:
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    held = [] if provider is None else [extensions.MemoryExtension(selection=provider)]
    monkeypatch.setattr(extensions, "_registered", held)


def _stamped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install the stand-in artifact below ``tmp_path`` and let one check write its stamp."""
    path = _install(tmp_path, monkeypatch)
    assert art.installed_artifact(path.parent) == path
    return path


def _bundled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, stamped: bool) -> Path:
    """Put the stand-in in a fake package data directory. Let one check write its stamp if asked."""
    cache = tmp_path / "cache"
    cache.mkdir()
    bundled = tmp_path / "package" / "selection_data"
    path, digest, size = write_stub(bundled)
    monkeypatch.setattr(art, "bundled_directory", lambda: bundled)
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {digest: size})
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(cache))
    reset_settings_caches()
    if stamped:
        assert art.installed_artifact(cache / "selection") == path
    return path


async def _block(client: Any) -> dict[str, Any]:
    return (await client.get("/healthz")).json()["selection"]


def _without_suspending(coro: Coroutine[Any, Any, dict[str, Any]]) -> dict[str, Any]:
    """Run a coroutine that must finish on its first step, so it awaited nothing."""
    try:
        coro.send(None)
    except StopIteration as done:
        return done.value
    coro.close()
    raise AssertionError("the coroutine waited on something")


async def test_the_default_block_names_no_provider_and_no_artifact(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hold_seat(monkeypatch)
    monkeypatch.delenv("MEMORY_LOCAL_SELECTION", raising=False)
    client = await make_service()
    assert await _block(client) == {"source": "none", "mode": "off", "artifact": None}


async def test_every_older_key_keeps_its_place_and_its_value(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hold_seat(monkeypatch, _Reporting({"state": "up"}))
    client = await make_service()
    body = (await client.get("/healthz")).json()
    assert list(body) == [*_OLD_KEYS, "selection"]
    assert body["status"] == "ok"
    assert body["role"] == "api"
    assert body["version"] == __version__
    assert body["llmEndpointConfigured"] is False
    assert body["embedderDim"] == {"expected": VECTOR_DIM, "actual": None, "ok": None}
    assert isinstance(body["warnings"], list)
    assert isinstance(body["workers"], dict)


async def test_an_extension_without_status_holds_the_seat_and_adds_no_report(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hold_seat(monkeypatch, _Bare())
    client = await make_service()
    assert await _block(client) == {"source": "extension", "mode": "off", "artifact": None}


async def test_an_extension_status_rides_in_the_block(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = {"state": "ready", "count": 3, "up": True, "gap": None}
    _hold_seat(monkeypatch, _Reporting(report))
    client = await make_service()
    assert (await _block(client))["extension"] == report


async def test_the_null_provider_status_passes_the_filter_unchanged(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hold_seat(monkeypatch, NoSelection())
    client = await make_service()
    assert (await _block(client))["extension"] == {"source": "none", "ready": False}


def test_the_providers_report_data_that_the_filter_keeps() -> None:
    local = ls.LocalSelectionProvider(None)  # type: ignore[arg-type]
    for provider in (NoSelection(), local):
        assert sanitize_status(provider.status()) == provider.status()
    assert local.status() == {"source": "local", "ready": True}


@pytest.mark.parametrize(
    "result",
    [
        {"Bad": 1, "ok_name": 1, "1x": 1, "a-b": 1, "": 1, "x" * 33: 1, "abc\n": 1, "good": 1},
        {1: 2, b"a": 1, "good": 1},
        {"f": 1.5, "l": [1], "d": {"a": 1}, "t": (1,), "b": b"x", "s": "a" * 65, "good": 1},
        {"e": ValueError("x"), "n": float("nan"), "good": 1},
    ],
    ids=["keys", "key-types", "value-types", "objects"],
)
async def test_unsafe_entries_drop_and_safe_ones_stay(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, result: dict[Any, Any]
) -> None:
    _hold_seat(monkeypatch, _Reporting(result))
    client = await make_service()
    assert (await _block(client))["extension"] == {"good": 1}


def test_the_filter_edges() -> None:
    assert sanitize_status({"x" * 32: "a" * 64}) == {"x" * 32: "a" * 64}
    assert sanitize_status({"ok": True, "flag": False, "none": None, "zero": 0}) == {
        "ok": True,
        "flag": False,
        "none": None,
        "zero": 0,
    }

    class Name(str):
        pass

    class Count(int):
        pass

    assert sanitize_status({"a": Name("x"), "b": Count(1), Name("c"): 1}) == {}


def test_the_filter_keeps_the_first_entries_up_to_the_cap() -> None:
    many = {f"k{i}": i for i in range(12)}
    assert list(sanitize_status(many)) == [f"k{i}" for i in range(MAX_STATUS_KEYS)]
    bad_first = {f"bad-{i}": i for i in range(5)} | many
    assert list(sanitize_status(bad_first)) == [f"k{i}" for i in range(MAX_STATUS_KEYS)]


@pytest.mark.parametrize("result", [[("a", 1)], "abc", None, 5, 1.5])
def test_a_report_that_is_no_mapping_is_empty(result: Any) -> None:
    assert sanitize_status(result) == {}


@pytest.mark.parametrize(
    "provider",
    [
        _Reporting([("good", 1)]),
        _Reporting(None),
        _Reporting({"bad-key": 1, "f": 1.5}),
        _Reporting(error=RuntimeError("secret-detail")),
        _Reporting(_HostileMapping(good=1)),
        _Reporting({"good": 1}, held=True),
    ],
    ids=["list", "none", "all-unsafe", "raises", "hostile", "slow"],
)
async def test_a_report_that_fails_or_is_empty_leaves_the_field_out(
    make_service: ServiceFactory,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    provider: _Reporting,
) -> None:
    if not provider.gate.is_set():  # only the held call hits the limit, and it must start in time
        monkeypatch.setattr(selection_health, "STATUS_TIMEOUT_S", 1.0)
    _hold_seat(monkeypatch, provider)
    client = await make_service()
    try:
        response = await client.get("/healthz")
    finally:
        provider.gate.set()
    assert provider.entered.is_set(), "the probe never called status()"
    body = response.json()
    assert body["selection"] == {"source": "extension", "mode": "off", "artifact": None}
    assert body["status"] == "ok"
    assert "secret-detail" not in response.text + caplog.text


async def test_a_hung_status_holds_one_thread_and_leaves_the_default_executor_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(selection_health, "STATUS_TIMEOUT_S", 1.0)  # the call must start in time
    provider = _Reporting({"good": 1}, held=True)
    _hold_seat(monkeypatch, provider)
    try:
        assert "extension" not in await selection_block()
        monkeypatch.setattr(selection_health, "STATUS_TIMEOUT_S", 0.02)
        for _ in range(49):
            assert "extension" not in await selection_block()
        assert provider.entered.wait(30)
        assert provider.calls == 1
        assert await asyncio.wait_for(asyncio.to_thread(lambda: 42), 30.0) == 42
        prefix = selection_health._STATUS_THREAD_PREFIX
        assert len([t for t in threading.enumerate() if t.name.startswith(prefix)]) == 1
    finally:
        provider.gate.set()
    assert selection_health._inflight is not None
    selection_health._inflight.result(5)
    monkeypatch.setattr(selection_health, "STATUS_TIMEOUT_S", 30.0)
    assert (await selection_block())["extension"] == {"good": 1}
    assert provider.calls == 2


async def test_an_endless_report_stops_at_the_limit_and_leaves_the_loop_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(selection_health, "STATUS_TIMEOUT_S", 1.0)  # the call must start in time
    endless = _Endless()
    _hold_seat(monkeypatch, _Reporting(endless))
    try:
        assert "extension" not in await selection_block()
        assert not endless.ended.is_set(), "the probe waited for the end of the report"
        assert await asyncio.wait_for(asyncio.to_thread(lambda: 42), 30.0) == 42
    finally:
        endless.stop.set()
    assert selection_health._inflight is not None
    selection_health._inflight.result(5)


async def test_the_extension_switch_off_hides_the_extension_and_never_calls_it(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _Reporting({"good": 1})
    _hold_seat(monkeypatch, provider)
    monkeypatch.setenv(extensions.ENV_VAR, "off")
    client = await make_service()
    assert await _block(client) == {"source": "none", "mode": "off", "artifact": None}
    assert provider.calls == 0


@needs_numpy
async def test_a_ready_local_provider_holds_the_seat_with_a_short_hash(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _hold_seat(monkeypatch)
    path = _stamped(tmp_path, monkeypatch)
    _knob(monkeypatch, "on")
    client = await make_service()
    block = await _block(client)
    assert block == {
        "source": "local",
        "mode": "on",
        "artifact": {"sha256": path.stem[:12], "ready": True},
    }
    assert len(block["artifact"]["sha256"]) == 12


@needs_numpy
async def test_a_bundled_file_shows_in_the_block_once_a_check_stamped_it(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _hold_seat(monkeypatch)
    path = _bundled(tmp_path, monkeypatch, stamped=False)
    _knob(monkeypatch, "on")
    client = await make_service()
    assert await _block(client) == {
        "source": "none",
        "mode": "on",
        "artifact": {"sha256": path.stem[:12], "ready": False},
    }
    assert art.installed_artifact(tmp_path / "cache" / "selection") == path
    assert await _block(client) == {
        "source": "local",
        "mode": "on",
        "artifact": {"sha256": path.stem[:12], "ready": True},
    }


@needs_numpy
async def test_the_probe_reads_no_artifact_bytes_of_a_bundled_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _hold_seat(monkeypatch)
    path = _bundled(tmp_path, monkeypatch, stamped=True)
    _knob(monkeypatch, "on")
    opened: list[str] = []
    real_open = io.open

    def spy_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the probe touched the artifact bytes or loaded a model")

    with monkeypatch.context() as patch:
        patch.setattr(io, "open", spy_open)
        patch.setattr(builtins, "open", spy_open)
        patch.setattr(hashlib, "file_digest", refuse)
        patch.setattr(hashlib, "sha256", refuse)
        patch.setattr(art, "_file_sha256", refuse)
        patch.setattr(art, "load_artifact", refuse)
        patch.setattr(art, "decode_artifact", refuse)
        patch.setattr(scoring, "numpy_module", refuse)
        block = await selection_block()
    assert block["source"] == "local"
    assert block["artifact"] == {"sha256": path.stem[:12], "ready": True}
    assert not [name for name in opened if name.endswith(f"{path.stem}.json")]
    assert [name for name in opened if name.endswith(".json")] == [
        str(tmp_path / "cache" / "selection" / "verified.json")
    ]


@needs_numpy
async def test_the_setting_off_leaves_a_ready_artifact_unused(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _hold_seat(monkeypatch)
    path = _stamped(tmp_path, monkeypatch)
    _knob(monkeypatch, "off")
    client = await make_service()
    assert await _block(client) == {
        "source": "none",
        "mode": "off",
        "artifact": {"sha256": path.stem[:12], "ready": True},
    }


async def test_the_setting_on_without_a_file_names_no_artifact(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _hold_seat(monkeypatch)
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {"0" * 64: 10})
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(tmp_path))
    _knob(monkeypatch, "on")
    client = await make_service()
    assert await _block(client) == {"source": "none", "mode": "on", "artifact": None}


async def test_a_file_of_the_wrong_size_names_no_artifact(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _hold_seat(monkeypatch)
    path = _install(tmp_path, monkeypatch)
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {path.stem: path.stat().st_size + 1})
    _knob(monkeypatch, "on")
    client = await make_service()
    assert (await _block(client))["artifact"] is None


async def test_a_file_that_no_check_stamped_is_present_but_not_ready_and_stays_unstamped(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _hold_seat(monkeypatch)
    path = _install(tmp_path, monkeypatch)
    _knob(monkeypatch, "on")
    client = await make_service()
    assert await _block(client) == {
        "source": "none",
        "mode": "on",
        "artifact": {"sha256": path.stem[:12], "ready": False},
    }
    assert sorted(entry.name for entry in path.parent.iterdir()) == [path.name]


@needs_numpy
async def test_a_changed_file_loses_its_ready_state(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _hold_seat(monkeypatch)
    path = _stamped(tmp_path, monkeypatch)
    client = await make_service()
    assert (await _block(client))["artifact"]["ready"] is True
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))
    assert (await _block(client))["artifact"]["ready"] is False


async def test_a_missing_numpy_makes_the_artifact_not_ready(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _hold_seat(monkeypatch)
    _stamped(tmp_path, monkeypatch)
    monkeypatch.setattr(art.importlib.util, "find_spec", lambda name: None)
    _knob(monkeypatch, "on")
    client = await make_service()
    block = await _block(client)
    assert (block["source"], block["artifact"]["ready"]) == ("none", False)


@needs_numpy
async def test_an_extension_that_holds_the_seat_wins_over_a_ready_local_provider(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _hold_seat(monkeypatch, _Bare())
    path = _stamped(tmp_path, monkeypatch)
    _knob(monkeypatch, "on")
    client = await make_service()
    assert await _block(client) == {
        "source": "extension",
        "mode": "on",
        "artifact": {"sha256": path.stem[:12], "ready": True},
    }


@needs_numpy
async def test_the_probe_reads_no_artifact_bytes_and_loads_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _hold_seat(monkeypatch)
    path = _stamped(tmp_path, monkeypatch)
    _knob(monkeypatch, "on")
    opened: list[str] = []
    real_open = io.open

    def spy_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the probe touched the artifact bytes or loaded a model")

    with monkeypatch.context() as patch:
        patch.setattr(io, "open", spy_open)
        patch.setattr(builtins, "open", spy_open)
        patch.setattr(hashlib, "file_digest", refuse)
        patch.setattr(hashlib, "sha256", refuse)
        patch.setattr(art, "_file_sha256", refuse)
        patch.setattr(art, "load_artifact", refuse)
        patch.setattr(art, "decode_artifact", refuse)
        patch.setattr(scoring, "numpy_module", refuse)
        patch.setattr(ls, "local_selection_provider", refuse)
        patch.setattr(ls, "_provider_for", refuse)
        block = await selection_block()
    assert block["source"] == "local"
    assert [name for name in opened if name.endswith(".json")] == [
        str(path.parent / "verified.json")
    ]


@needs_numpy
async def test_the_route_opens_no_artifact_file(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _hold_seat(monkeypatch)
    path = _stamped(tmp_path, monkeypatch)
    _knob(monkeypatch, "on")
    client = await make_service()
    opened: list[str] = []
    real_open = io.open

    def spy_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", spy_open)
    monkeypatch.setattr(builtins, "open", spy_open)
    assert (await _block(client))["source"] == "local"
    assert not [name for name in opened if name.endswith(f"{path.stem}.json")]
    assert any(name.endswith("verified.json") for name in opened)


@pytest.mark.parametrize("setup", ["default", "local", "extension"])
def test_the_block_without_a_report_waits_on_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, setup: str
) -> None:
    _hold_seat(monkeypatch, _Bare() if setup == "extension" else None)
    if setup == "local":
        _stamped(tmp_path, monkeypatch)
        _knob(monkeypatch, "on")
    assert _without_suspending(selection_block())["source"] in {"none", "local", "extension"}


def test_the_wait_check_catches_a_coroutine_that_yields() -> None:
    with pytest.raises(AssertionError, match="waited"):
        _without_suspending(asyncio.sleep(0))  # type: ignore[arg-type]


@needs_numpy
async def test_the_open_block_holds_only_fixed_words_a_short_hash_and_safe_scalars(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``/healthz`` has no auth, so nothing that names a path, a key, a user or a row may appear."""
    _hold_seat(monkeypatch, _Reporting({"state": "ready", "count": 2, "up": True}))
    path = _stamped(tmp_path, monkeypatch)
    _knob(monkeypatch, "on")
    client = await make_service()
    response = await client.get("/healthz")
    block = response.json()["selection"]
    text = json.dumps(block)
    assert set(block) == {"source", "mode", "artifact", "extension"}
    assert set(block["artifact"]) == {"sha256", "ready"}
    assert block["source"] in {"extension", "local", "none"}
    assert block["mode"] in {"on", "off"}
    assert not re.search(r"[0-9a-f]{13,}", text)
    assert path.stem not in text
    assert str(tmp_path) not in text
    assert tmp_path.name not in text
    assert TOKEN not in text
    assert "/" not in text
    assert "\\" not in text
    assert "://" not in text


_PROBE_SCRIPT = textwrap.dedent(
    """
    import asyncio, json, sys
    from memtrunk_memory.shared import selection_artifact as art
    if len(sys.argv) > 2:
        art.SELECTION_ARTIFACTS = {sys.argv[1]: int(sys.argv[2])}
    from memtrunk_memory.shared.selection_health import selection_block
    block = asyncio.run(selection_block())
    print(json.dumps({"block": block, "numpy": "numpy" in sys.modules}))
    """
)


@pytest.mark.parametrize(
    ("setup", "source"),
    [
        ("default", "none"),
        ("unstamped", "none"),
        pytest.param("ready", "local", marks=needs_numpy),
    ],
)
def test_the_probe_never_imports_numpy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, setup: str, source: str
) -> None:
    """A clean interpreter runs the block: the registry, the size and the stamp load no array library."""
    _hold_seat(monkeypatch)
    monkeypatch.setenv(extensions.ENV_VAR, "off")
    args: list[str] = []
    if setup == "default":
        monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(tmp_path))
    else:
        path = (
            _stamped(tmp_path, monkeypatch) if setup == "ready" else _install(tmp_path, monkeypatch)
        )
        args = [path.stem, str(path.stat().st_size)]
    _knob(monkeypatch, "on")
    done = subprocess.run(
        [sys.executable, "-I", "-c", _PROBE_SCRIPT, *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report["block"]["source"] == source
    assert report["numpy"] is False
