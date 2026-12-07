"""The ``local`` embedding provider: in-process embedding with the model of the embedder service.

Every test runs against a fake ``fastembed`` and a fake ``huggingface_hub``, so the default run
downloads nothing and loads no model. The real model is checked by the ``network`` parity test in
``embedder/tests/test_local_embedder_parity.py``.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.machinery
import io
import logging
import os
import pwd
import socket
import stat
import subprocess
import sys
import threading
import time
import types
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from memtrunk_memory import mcp_server
from memtrunk_memory.clients import embedder_client, local_embedder
from memtrunk_memory.clients.embedder_client import (
    current_embedder_model,
    embed_documents_classified,
    get_embedder,
)
from memtrunk_memory.clients.local_embedder import (
    LOCAL_MODEL_FILES,
    LOCAL_MODEL_NAME,
    LOCAL_MODEL_SPEC,
    LocalEmbedder,
    LocalEmbedderUnavailable,
    LocalModelError,
    ensure_model,
    resolve_cache_dir,
)
from memtrunk_memory.shared.settings import MemorySettings, get_memory_settings
from tests.settings_support import reset_settings_caches

_WIDTH = 384
HANG_GUARD_SEC = 60.0
_MODEL_FILE = "onnx/model_quint8_avx2_not_recommended.onnx"
_REVISION = "44f0b8af0f487acd0ccf1a7cb7ae7a29a6dfc09c"
_REPO = "hotchpotch/bekko-embedding-v1-a25m"
_FAKE_FILES = {rel: f"fake content of {rel}".encode() for rel in LOCAL_MODEL_FILES}
_FAKE_PINS = {
    rel: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    for rel, data in _FAKE_FILES.items()
}


class _Vector:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def tolist(self) -> list[float]:
        return list(self._values)


class _Tokenizer:
    def __init__(self, padding: dict[str, Any] | None) -> None:
        self.padding = padding
        self.truncation: list[int] = []
        self.padding_calls: list[dict[str, Any]] = []

    def enable_truncation(self, max_length: int) -> None:
        self.truncation.append(max_length)

    def enable_padding(self, **kwargs: Any) -> None:
        self.padding_calls.append(kwargs)


class _EventStream(io.StringIO):
    """A stderr stand-in that records each write in the shared event list."""

    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self._events = events

    def write(self, text: str) -> int:
        if text.strip():
            self._events.append(f"stderr:{text.strip()}")
        return super().write(text)


@dataclass
class _Fake:
    """What the fake ``fastembed`` and ``huggingface_hub`` saw."""

    events: list[str] = field(default_factory=list)
    constructed: list[dict[str, Any]] = field(default_factory=list)
    custom_models: list[dict[str, Any]] = field(default_factory=list)
    downloads: list[dict[str, Any]] = field(default_factory=list)
    batch_sizes: list[int] = field(default_factory=list)
    tokenizers: list[_Tokenizer] = field(default_factory=list)
    stderr: _EventStream | None = None


def _install_fake_fastembed(
    monkeypatch: pytest.MonkeyPatch,
    *,
    shipped_padding: dict[str, Any] | None = None,
    load_delay: float = 0.0,
    load_gate: threading.Event | None = None,
) -> _Fake:
    fake = _Fake()
    fake.stderr = _EventStream(fake.events)
    monkeypatch.setattr(sys, "stderr", fake.stderr)
    supported: list[str] = []

    class PoolingType(Enum):
        MEAN = "mean"

    class ModelSource:
        def __init__(self, hf: str) -> None:
            self.hf = hf

    class TextEmbedding:
        @classmethod
        def list_supported_models(cls) -> list[dict[str, str]]:
            return [{"model": name} for name in supported]

        @classmethod
        def add_custom_model(cls, **kwargs: Any) -> None:
            fake.custom_models.append(kwargs)
            supported.append(kwargs["model"])

        def __init__(self, model_name: str, **kwargs: Any) -> None:
            fake.events.append("construct")
            time.sleep(load_delay)
            if load_gate is not None:
                load_gate.wait(HANG_GUARD_SEC)
            fake.constructed.append({"model_name": model_name, **kwargs})
            tokenizer = _Tokenizer(shipped_padding)
            fake.tokenizers.append(tokenizer)
            self.model = types.SimpleNamespace(tokenizer=tokenizer)

        def embed(self, texts: list[str], batch_size: int = 256) -> Any:
            fake.batch_sizes.append(batch_size)
            for text in texts:
                yield _Vector([float(len(text)), *([0.0] * (_WIDTH - 1))])

    def snapshot_download(**kwargs: Any) -> str:
        fake.events.append("download")
        fake.downloads.append(kwargs)
        snapshot = _snapshot(Path(kwargs["cache_dir"]))
        if kwargs["local_files_only"]:
            # The real hub returns an existing snapshot folder without checking the patterns.
            if snapshot.is_dir():
                return str(snapshot)
            raise OSError("cannot find the requested files in the disk cache")
        for pattern in kwargs["allow_patterns"]:
            target = snapshot / pattern
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(_FAKE_FILES[pattern])
        return str(snapshot)

    modules = {
        "fastembed": types.ModuleType("fastembed"),
        "fastembed.common": types.ModuleType("fastembed.common"),
        "fastembed.common.model_description": types.ModuleType(
            "fastembed.common.model_description"
        ),
        "huggingface_hub": types.ModuleType("huggingface_hub"),
    }
    modules["fastembed"].TextEmbedding = TextEmbedding  # type: ignore[attr-defined]
    modules["fastembed.common.model_description"].ModelSource = ModelSource  # type: ignore[attr-defined]
    modules["fastembed.common.model_description"].PoolingType = PoolingType  # type: ignore[attr-defined]
    modules["huggingface_hub"].snapshot_download = snapshot_download  # type: ignore[attr-defined]
    for name, module in modules.items():
        module.__spec__ = importlib.machinery.ModuleSpec(name, None)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(local_embedder, "LOCAL_MODEL_FILES", _FAKE_PINS)
    return fake


def _snapshot(cache_dir: Path) -> Path:
    return cache_dir / f"models--{_REPO.replace('/', '--')}" / "snapshots" / _REVISION


def _prime_cache(cache_dir: Path) -> Path:
    """A cache that holds every pinned fake file, in a directory that only the user can write."""
    snapshot = _snapshot(cache_dir)
    for rel, data in _FAKE_FILES.items():
        (snapshot / rel).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / rel).write_bytes(data)
    cache_dir.chmod(0o700)
    return snapshot


def _use_provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: str = "local") -> Path:
    """Select the provider with a home directory under ``tmp_path``. Return the default cache."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", provider)
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path / "state"))
    for name in ("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", "MEMORY_LOCAL_EMBEDDER_THREADS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    reset_settings_caches()
    return tmp_path / "home" / ".memtrunk" / "models"


def _configured_cache_dir() -> Path:
    return resolve_cache_dir(get_memory_settings().memory_local_embedder_cache_dir)


def _local_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == "memtrunk_memory"]


def test_the_registry_entry_is_the_pinned_snapshot() -> None:
    assert LOCAL_MODEL_SPEC == {
        "hf": _REPO,
        "revision": _REVISION,
        "model_file": _MODEL_FILE,
        "dim": _WIDTH,
        "pooling": "MEAN",
        "normalization": True,
    }


def test_local_provider_embeds_and_sets_model_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)

    embedder = get_embedder()

    assert isinstance(embedder, LocalEmbedder)
    assert current_embedder_model() == "hotchpotch/bekko-embedding-v1-a25m-quint8"
    assert current_embedder_model() == LOCAL_MODEL_NAME
    assert fake.constructed == [] and fake.downloads == [], "building the embedder loads nothing"

    vectors = embedder.embed_documents(["a", "bbb"])

    assert [len(v) for v in vectors] == [_WIDTH, _WIDTH]
    assert [v[0] for v in vectors] == [1.0, 3.0]
    assert embedder.embed_query("bbb") == vectors[1]
    [built] = fake.constructed
    assert built == {
        "model_name": LOCAL_MODEL_NAME,
        "cache_dir": str(cache_dir),
        "enable_cpu_mem_arena": False,
        "specific_model_path": str(_snapshot(cache_dir)),
        "threads": 2,
    }
    assert fake.batch_sizes == [8, 8]


def test_local_provider_registers_the_pinned_model_like_the_service(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)

    get_embedder().embed_documents(["x"])  # type: ignore[union-attr]

    [custom] = fake.custom_models
    assert custom["model"] == LOCAL_MODEL_NAME
    assert custom["pooling"].name == "MEAN"
    assert custom["normalization"] is True
    assert custom["sources"].hf == _REPO
    assert (custom["dim"], custom["model_file"]) == (384, _MODEL_FILE)
    [download] = fake.downloads
    assert download == {
        "repo_id": _REPO,
        "revision": _REVISION,
        "cache_dir": str(cache_dir),
        "allow_patterns": list(_FAKE_FILES),
        "local_files_only": False,
    }


def test_local_provider_clamps_truncation_and_undoes_fixed_padding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shipped = {"length": 128, "pad_id": 5, "pad_token": "<p>", "direction": "left"}
    fake = _install_fake_fastembed(monkeypatch, shipped_padding=shipped)
    _use_provider(monkeypatch, tmp_path)

    get_embedder().embed_documents(["x"])  # type: ignore[union-attr]

    [tokenizer] = fake.tokenizers
    assert tokenizer.truncation == [256]
    assert tokenizer.padding_calls == [
        {"pad_id": 5, "pad_token": "<p>", "direction": "left", "pad_type_id": 0}
    ]


def test_local_provider_keeps_batch_longest_padding_as_shipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch, shipped_padding={"strategy": "BatchLongest"})
    _use_provider(monkeypatch, tmp_path)

    get_embedder().embed_documents(["x"])  # type: ignore[union-attr]

    [tokenizer] = fake.tokenizers
    assert tokenizer.truncation == [256] and tokenizer.padding_calls == []


def test_local_provider_loads_from_a_primed_cache_without_a_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    snapshot = _prime_cache(_use_provider(monkeypatch, tmp_path))

    assert len(get_embedder().embed_documents(["x"])[0]) == _WIDTH  # type: ignore[union-attr]

    assert fake.downloads == []
    assert fake.stderr is not None and fake.stderr.getvalue() == ""
    assert fake.constructed[0]["specific_model_path"] == str(snapshot)


def test_default_cache_dir_is_per_user_and_ignores_the_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    expected = tmp_path / "home" / ".memtrunk" / "models"
    _use_provider(monkeypatch, tmp_path)
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path / "somewhere-else"))
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        monkeypatch.chdir(tmp_path / name)
        reset_settings_caches()
        assert _configured_cache_dir() == expected


def test_cache_dir_follows_the_setting_and_an_empty_value_keeps_the_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    default = _use_provider(monkeypatch, tmp_path)

    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(tmp_path / "elsewhere"))
    reset_settings_caches()
    assert _configured_cache_dir() == tmp_path / "elsewhere"

    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", "~/other")
    reset_settings_caches()
    assert _configured_cache_dir() == tmp_path / "home" / "other"

    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", "")
    reset_settings_caches()
    assert _configured_cache_dir() == default


@pytest.mark.parametrize("value", ["models", "./models", "../models"])
def test_a_relative_cache_dir_is_a_config_error(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", value)
    with pytest.raises(
        ValidationError, match="MEMORY_LOCAL_EMBEDDER_CACHE_DIR must be an absolute path"
    ):
        MemorySettings()


def test_the_cache_dir_is_created_for_the_user_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    previous = os.umask(0o000)
    try:
        get_embedder().embed_query("x")  # type: ignore[union-attr]
    finally:
        os.umask(previous)

    assert stat.S_IMODE(cache_dir.stat().st_mode) == 0o700


def test_first_use_line_prints_once_before_the_download_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    embedder = get_embedder()
    assert embedder is not None

    embedder.embed_documents(["one"])
    embedder.embed_query("two")
    embedder.embed_documents(["three"])

    assert fake.stderr is not None
    lines = fake.stderr.getvalue().splitlines()
    assert len(lines) == 1
    parts = (
        "https://huggingface.co",
        "158 MB",
        str(cache_dir),
        "HF_HUB_OFFLINE=1",
        LOCAL_MODEL_NAME,
    )
    for part in parts:
        assert part in lines[0]
    assert fake.events.index(f"stderr:{lines[0]}") < fake.events.index("download")
    assert len(fake.downloads) == 1


def test_local_provider_without_fastembed_reports_one_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "fastembed", None)
    _use_provider(monkeypatch, tmp_path)

    with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
        assert get_embedder() is None
        assert get_embedder() is None

    [record] = _local_records(caplog)
    assert record.levelno == logging.ERROR
    for part in ("MEMORY_EMBEDDING_PROVIDER=local", "fastembed", "memtrunk-memory[local]"):
        assert part in record.getMessage()
    assert "\n" not in record.getMessage()
    assert current_embedder_model() is None


async def test_local_provider_without_fastembed_keeps_recall_lexical(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "fastembed", None)
    _use_provider(monkeypatch, tmp_path)

    assert await embed_documents_classified(get_embedder(), ["x"], log_prefix="t") == (
        [None],
        "unavailable",
        None,
    )


def test_local_provider_offline_without_cache_degrades_to_lexical(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    embedder = get_embedder()
    assert embedder is not None

    with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
        for _ in range(3):
            with pytest.raises(LocalEmbedderUnavailable):
                embedder.embed_query("hello")

    [record] = _local_records(caplog)
    assert record.levelno == logging.WARNING
    assert "stays lexical" in record.getMessage() and "\n" not in record.getMessage()
    assert [d["local_files_only"] for d in fake.downloads] == [True], "one attempt, no network"
    assert fake.stderr is not None and fake.stderr.getvalue() == "", "no download notice"
    assert fake.constructed == []
    assert not cache_dir.exists()


async def test_offline_failure_is_unavailable_for_the_callers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_fastembed(monkeypatch)
    _use_provider(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    vectors, kind, error_type = await embed_documents_classified(
        get_embedder(), ["x", "y"], log_prefix="t"
    )

    assert (vectors, kind, error_type) == ([None, None], "unavailable", "LocalEmbedderUnavailable")


def test_a_failed_load_is_retried_after_the_cooldown_and_recovers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    embedder = get_embedder()
    assert embedder is not None
    with pytest.raises(LocalEmbedderUnavailable):
        embedder.embed_query("hello")

    monkeypatch.delenv("HF_HUB_OFFLINE")
    with pytest.raises(LocalEmbedderUnavailable):
        embedder.embed_query("still inside the first cooldown")
    assert len(fake.downloads) == 1

    monkeypatch.setattr(embedder, "_retry_at", 0.0)
    assert len(embedder.embed_query("hello")) == _WIDTH
    assert [d["local_files_only"] for d in fake.downloads] == [True, False]
    assert cache_dir.exists()


def test_an_empty_batch_loads_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)

    assert LocalEmbedder(cache_dir).embed_documents([]) == []
    assert fake.events == []


def test_concurrent_first_calls_load_the_model_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch, load_delay=0.2)
    embedder = LocalEmbedder(_use_provider(monkeypatch, tmp_path))
    results: list[list[float]] = []

    threads = [
        threading.Thread(target=lambda: results.append(embedder.embed_query("same")))
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert len(fake.constructed) == 1 and len(fake.downloads) == 1
    assert len(results) == 4 and all(len(r) == _WIDTH for r in results)


async def test_a_caller_deadline_does_not_cancel_the_model_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A deadline stops the wait, not the thread: the load finishes once, and the next call reuses
    the model. The load waits on a gate, so no clock decides the order."""
    gate = threading.Event()
    fake = _install_fake_fastembed(monkeypatch, load_gate=gate)
    embedder = LocalEmbedder(_use_provider(monkeypatch, tmp_path))
    loop = asyncio.get_running_loop()

    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(loop.run_in_executor(None, embedder.embed_query, "q"), 0.1)
        assert fake.constructed == [], "the thread is still inside the load"
    finally:
        gate.set()
    assert len(await asyncio.to_thread(embedder.embed_query, "q")) == _WIDTH
    assert len(fake.constructed) == 1


def test_the_pinned_files_are_the_real_model_files() -> None:
    assert {rel: (pin["size"], pin["sha256"]) for rel, pin in LOCAL_MODEL_FILES.items()} == {
        _MODEL_FILE: (
            124034810,
            "0048a14dfdc9adc105920810e4faa467ce66b5311f863ebb5e22cf4842e09c3b",
        ),
        "tokenizer.json": (
            34363442,
            "8bd47075711f75a143d1b78e01a41cc65c1c591b00d3cfeffc23db07adce1392",
        ),
        "tokenizer_config.json": (
            46634,
            "2ee40d1066ac855e1ea38ac422dbe1f3ddf84c9d415e79272adce569668f3de4",
        ),
        "config.json": (
            1749,
            "1719a7afae7032fd3b1320af2673740a17ac5fa7e6a12bb5b09e2611bfe8305a",
        ),
        "special_tokens_map.json": (
            1051,
            "6e3204c5a4004719c185007a745d1940471a6fb02521cfa0a00306dbb6bc5903",
        ),
    }
    assert sum(pin["size"] for pin in LOCAL_MODEL_FILES.values()) == 158447686
    assert local_embedder._DOWNLOAD_MEGABYTES == 158
    assert LOCAL_MODEL_SPEC["model_file"] in LOCAL_MODEL_FILES


def _load_error(embedder: LocalEmbedder) -> str:
    with pytest.raises(LocalEmbedderUnavailable):
        embedder.embed_query("hello")
    return ""


@pytest.mark.parametrize("victim", [_MODEL_FILE, "tokenizer.json", "config.json"])
@pytest.mark.parametrize("damage", ["planted", "truncated"])
def test_a_wrong_model_file_is_refused_with_the_hint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    victim: str,
    damage: str,
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    snapshot = _prime_cache(cache_dir)
    original = _FAKE_FILES[victim]
    planted = b"PLANTED" + original[7:] if damage == "planted" else original[: len(original) // 2]
    (snapshot / victim).write_bytes(planted)
    embedder = LocalEmbedder(cache_dir)

    with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
        _load_error(embedder)

    assert fake.constructed == [] and fake.downloads == [], "nothing loads, nothing downloads"
    [record] = _local_records(caplog)
    message = record.getMessage()
    assert "\n" not in message and "stays lexical" in message
    for part in (
        victim,
        str(cache_dir),
        "Remove the directory models--hotchpotch--bekko-embedding-v1-a25m inside it and run again",
    ):
        assert part in message


def test_a_symlink_to_another_file_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    snapshot = _prime_cache(cache_dir)
    elsewhere = tmp_path / "elsewhere.onnx"
    elsewhere.write_bytes(b"another model")
    (snapshot / _MODEL_FILE).unlink()
    (snapshot / _MODEL_FILE).symlink_to(elsewhere)

    _load_error(LocalEmbedder(cache_dir))

    assert fake.constructed == []


class _FakeClock:
    """A clock that moves only when a test moves it, so no test depends on the speed of a host."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


def test_a_repaired_cache_recovers_after_the_cooldown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    clock = _FakeClock()
    monkeypatch.setattr(local_embedder, "time", types.SimpleNamespace(monotonic=clock.monotonic))
    cache_dir = _use_provider(monkeypatch, tmp_path)
    snapshot = _prime_cache(cache_dir)
    (snapshot / _MODEL_FILE).write_bytes(b"damaged")
    embedder = LocalEmbedder(cache_dir)
    _load_error(embedder)

    (snapshot / _MODEL_FILE).write_bytes(_FAKE_FILES[_MODEL_FILE])
    clock.now += local_embedder.RETRY_COOLDOWN_SEC - 1
    _load_error(embedder)
    assert fake.constructed == [], "the cooldown still holds"

    clock.now += 2
    assert len(embedder.embed_query("hello")) == _WIDTH
    assert len(fake.constructed) == 1


def test_a_partial_cache_downloads_the_missing_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    snapshot = _prime_cache(cache_dir)
    (snapshot / "tokenizer.json").unlink()

    assert len(LocalEmbedder(cache_dir).embed_query("hello")) == _WIDTH

    assert [d["local_files_only"] for d in fake.downloads] == [False]
    assert (snapshot / "tokenizer.json").read_bytes() == _FAKE_FILES["tokenizer.json"]
    assert fake.stderr is not None and len(fake.stderr.getvalue().splitlines()) == 1


def test_a_partial_cache_offline_is_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    (_prime_cache(cache_dir) / "tokenizer.json").unlink()

    with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
        _load_error(LocalEmbedder(cache_dir))

    assert fake.constructed == []
    [record] = _local_records(caplog)
    for part in (
        "tokenizer.json is missing",
        str(cache_dir),
        "HF_HUB_OFFLINE unset",
        "remove the directory models--hotchpotch--bekko-embedding-v1-a25m inside it",
    ):
        assert part in record.getMessage()


def test_a_correct_cache_loads_with_no_network_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    _prime_cache(cache_dir)
    attempts: list[object] = []

    def blocked(self: socket.socket, address: object) -> None:
        attempts.append(address)
        raise OSError("network call blocked")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    for offline in ("", "1"):
        monkeypatch.setenv("HF_HUB_OFFLINE", offline)
        assert len(LocalEmbedder(cache_dir).embed_query("hello")) == _WIDTH

    assert attempts == [] and fake.downloads == []


def test_the_stamp_skips_the_hash_only_for_an_unchanged_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    snapshot = _prime_cache(cache_dir)
    hashed: list[str] = []
    real_sha256 = local_embedder._sha256
    monkeypatch.setattr(
        local_embedder, "_sha256", lambda path: hashed.append(path.name) or real_sha256(path)
    )

    LocalEmbedder(cache_dir).embed_query("first")
    assert len(hashed) == len(_FAKE_FILES), "the first load hashes every pinned file"

    hashed.clear()
    LocalEmbedder(cache_dir).embed_query("second")
    assert hashed == [], "the second load trusts the stamp"

    (snapshot / "config.json").write_bytes(b"Z" * len(_FAKE_FILES["config.json"]))
    _load_error(LocalEmbedder(cache_dir))
    assert hashed == ["config.json"], "a changed file is hashed again and refused"


def test_a_stamp_from_other_pins_is_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The file is unchanged, but the pin moved on: the old stamp must not vouch for it."""
    _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    _prime_cache(cache_dir)
    LocalEmbedder(cache_dir).embed_query("first")
    newer_pin = {"sha256": "1" * 64, "size": len(_FAKE_FILES[_MODEL_FILE])}
    monkeypatch.setattr(local_embedder, "LOCAL_MODEL_FILES", {**_FAKE_PINS, _MODEL_FILE: newer_pin})

    _load_error(LocalEmbedder(cache_dir))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
@pytest.mark.parametrize("mode", [0o775, 0o757, 0o777])
def test_a_cache_that_others_can_write_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    mode: int,
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    _prime_cache(cache_dir)
    cache_dir.chmod(mode)

    with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
        _load_error(LocalEmbedder(cache_dir))

    assert fake.constructed == [] and fake.downloads == []
    [record] = _local_records(caplog)
    for part in (
        str(cache_dir),
        f"mode {mode:04o}",
        "chmod go-w",
        "MEMORY_LOCAL_EMBEDDER_CACHE_DIR",
    ):
        assert part in record.getMessage()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX owners")
def test_a_cache_that_another_user_owns_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    _prime_cache(cache_dir)
    monkeypatch.setattr(os, "getuid", lambda: os.stat(cache_dir).st_uid + 1)

    _load_error(LocalEmbedder(cache_dir))

    assert fake.constructed == []


def test_the_download_line_names_the_endpoint_that_the_hub_uses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    _use_provider(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_ENDPOINT", "https://user:secret-token@mirror.example.org:8443/hub?x=1")

    get_embedder().embed_query("hello")  # type: ignore[union-attr]

    assert fake.stderr is not None
    [line] = fake.stderr.getvalue().splitlines()
    assert "from https://mirror.example.org:8443 to" in line
    assert "huggingface.co" not in line
    assert "secret-token" not in line and "user" not in line.split(" to ")[0].split(" from ")[1]


def test_the_thread_cap_reaches_onnx_runtime_and_zero_leaves_it_uncapped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    _use_provider(monkeypatch, tmp_path)
    for value in ("1", "4", "0"):
        monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_THREADS", value)
        reset_settings_caches()
        embedder_client.reset_model_singletons()
        get_embedder().embed_query("hello")  # type: ignore[union-attr]

    assert [c["threads"] for c in fake.constructed] == [1, 4, None]


def test_a_negative_thread_cap_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_THREADS", "-1")
    with pytest.raises(ValidationError):
        MemorySettings()


_NO_HOME_LINE = (
    "[memory] MEMORY_EMBEDDING_PROVIDER=local has no home directory. "
    "Set MEMORY_LOCAL_EMBEDDER_CACHE_DIR to an absolute path. Recall stays lexical."
)
_REMEDY = "Remove the directory models--hotchpotch--bekko-embedding-v1-a25m inside it"


def _no_home(monkeypatch: pytest.MonkeyPatch) -> None:
    """No HOME and no passwd entry, as in a container that runs with an unknown user id."""

    def unknown_user(uid: int) -> None:
        raise KeyError(f"getpwuid(): uid not found: {uid}")

    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setattr(pwd, "getpwuid", unknown_user)


def _relative_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", "relhome")


@pytest.mark.parametrize("provider", ["remote", "local", "fake", "none"])
def test_the_settings_load_with_no_home_directory(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    _no_home(monkeypatch)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", provider)

    settings = MemorySettings()

    assert settings.memory_embedding_provider == provider
    assert settings.memory_local_embedder_cache_dir == "~/.memtrunk/models"


@pytest.mark.parametrize("case", ["no-passwd-entry", "relative-home"])
def test_no_home_directory_reports_one_line_and_builds_no_embedder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    _use_provider(monkeypatch, tmp_path)
    if case == "relative-home":
        _relative_home(monkeypatch, tmp_path)
    else:
        _no_home(monkeypatch)

    with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
        assert get_embedder() is None
        assert get_embedder() is None

    [record] = _local_records(caplog)
    assert record.levelno == logging.ERROR and record.getMessage() == _NO_HOME_LINE
    assert current_embedder_model() is None
    assert fake.events == [] and not (tmp_path / "relhome").exists()


def test_an_absolute_cache_setting_works_with_no_home_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_fastembed(monkeypatch)
    _use_provider(monkeypatch, tmp_path)
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(tmp_path / "models"))
    _no_home(monkeypatch)
    reset_settings_caches()

    embedder = get_embedder()

    assert isinstance(embedder, LocalEmbedder)
    assert len(embedder.embed_query("hello")) == _WIDTH


def _mcp(name: str, arguments: dict[str, Any]) -> Any:
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    return mcp_server.handle_payload(mcp_server.mcp_actor("u1"), "key-1", payload)


async def _lexical_recall_returns_the_row() -> None:
    status, stored = await _mcp(
        "memory_remember", {"content": "Deploys run from the Makefile.", "project": "/work/p"}
    )
    assert status == 200 and stored["result"]["isError"] is False
    status, reply = await _mcp(
        "memory_recall", {"query": "how do deploys run", "project": "/work/p"}
    )
    assert status == 200 and reply["result"]["isError"] is False, reply
    assert "Makefile" in reply["result"]["content"][0]["text"]


@pytest.mark.parametrize("case", ["no-passwd-entry", "relative-home"])
async def test_recall_returns_the_lexical_rows_when_the_home_directory_is_unknown(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str
) -> None:
    _install_fake_fastembed(monkeypatch)
    _use_provider(monkeypatch, tmp_path)
    if case == "relative-home":
        _relative_home(monkeypatch, tmp_path)
    else:
        _no_home(monkeypatch)
    embedder_client.reset_model_singletons()

    await _lexical_recall_returns_the_row()


async def test_recall_returns_the_lexical_rows_when_the_provider_build_raises(
    db_engine: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _install_fake_fastembed(monkeypatch)
    _use_provider(monkeypatch, tmp_path)

    def broken(*args: object, **kwargs: object) -> None:
        raise KeyError("unexpected failure of the provider build")

    monkeypatch.setattr(embedder_client, "build_local_embedder", broken)
    embedder_client.reset_model_singletons()

    with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
        await _lexical_recall_returns_the_row()

    errors = [r for r in _local_records(caplog) if r.levelno >= logging.ERROR]
    [record] = errors
    assert "local embedder build failed, recall stays lexical" in record.getMessage()
    assert "KeyError" in record.getMessage()


def test_a_replaced_file_with_the_same_size_and_time_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The inode in the stamp catches a file that another file replaced under the same name."""
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    snapshot = _prime_cache(cache_dir)
    LocalEmbedder(cache_dir).embed_query("first")
    target = snapshot / "config.json"
    before = target.stat()
    replacement = snapshot / "config.json.new"
    replacement.write_bytes(b"Y" * before.st_size)
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(replacement, target)
    after = target.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert after.st_ino != before.st_ino
    fake.constructed.clear()

    _load_error(LocalEmbedder(cache_dir))

    assert fake.constructed == []


def _restore_mtime_after(path: Path, data: bytes) -> None:
    before = path.stat()
    path.write_bytes(data)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
@pytest.mark.parametrize("writable_dirs", [False, True])
def test_a_group_member_cannot_forge_a_stamped_file_in_an_enterable_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    writable_dirs: bool,
) -> None:
    """Umask 002 and a cache root of mode 755: files are 664, so a group member could change a
    small file in place and restore its time. The inode stays and the stamp would match."""
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    snapshot = _prime_cache(cache_dir)
    LocalEmbedder(cache_dir).embed_query("first")
    fake.constructed.clear()
    cache_dir.chmod(0o755)
    for path in (cache_dir / local_embedder._REPO_DIR).rglob("*"):
        path.chmod((0o775 if writable_dirs else 0o755) if path.is_dir() else 0o664)
    _restore_mtime_after(snapshot / "config.json", b"Z" * len(_FAKE_FILES["config.json"]))

    with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
        _load_error(LocalEmbedder(cache_dir))

    assert fake.constructed == []
    [record] = _local_records(caplog)
    for part in (str(cache_dir), "another user can enter the cache", "chmod -R go-w"):
        assert part in record.getMessage()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
@pytest.mark.parametrize("where", ["repo", "snapshots", "onnx"])
def test_a_directory_that_others_can_write_below_an_enterable_root_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, where: str
) -> None:
    """Another user could replace a file by rename in such a directory."""
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    snapshot = _prime_cache(cache_dir)
    cache_dir.chmod(0o755)
    directory = {
        "repo": cache_dir / local_embedder._REPO_DIR,
        "snapshots": snapshot.parent,
        "onnx": snapshot / "onnx",
    }[where]
    directory.chmod(0o757)

    _load_error(LocalEmbedder(cache_dir))

    assert fake.constructed == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_a_group_writable_tree_below_a_root_that_only_the_owner_can_enter_is_allowed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The default setup under umask 002: the hub library makes 775 and 664, nobody can enter."""
    _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    _prime_cache(cache_dir)
    for path in (cache_dir / local_embedder._REPO_DIR).rglob("*"):
        path.chmod(0o775 if path.is_dir() else 0o664)
    assert stat.S_IMODE(cache_dir.stat().st_mode) == 0o700

    assert len(LocalEmbedder(cache_dir).embed_query("hello")) == _WIDTH


def test_the_remedy_names_the_model_directory_and_not_the_whole_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    snapshot = _prime_cache(cache_dir)
    (snapshot / _MODEL_FILE).write_bytes(b"damaged")
    (snapshot / "tokenizer.json").unlink()

    with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
        _load_error(LocalEmbedder(cache_dir))
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        _load_error(LocalEmbedder(cache_dir))

    messages = [r.getMessage() for r in _local_records(caplog)]
    assert len(messages) == 2
    assert all(_REMEDY in m and "Remove that directory" not in m for m in messages)
    assert local_embedder._REPO_DIR == f"models--{_REPO.replace('/', '--')}"


def test_ensure_model_downloads_checks_and_returns_the_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "fastembed", None)

    snapshot = ensure_model(cache_dir)
    again = ensure_model(cache_dir)

    assert snapshot == again == _snapshot(cache_dir)
    assert all((snapshot / rel).read_bytes() == data for rel, data in _FAKE_FILES.items())
    assert len(fake.downloads) == 1 and fake.constructed == []
    assert (cache_dir / local_embedder._STAMP_NAME).is_file()
    assert fake.stderr is not None and len(fake.stderr.getvalue().splitlines()) == 1
    assert stat.S_IMODE(cache_dir.stat().st_mode) == 0o700


def test_the_first_embed_after_ensure_model_downloads_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    ensure_model(cache_dir)
    assert fake.stderr is not None
    notice = fake.stderr.getvalue()

    assert len(get_embedder().embed_query("hello")) == _WIDTH  # type: ignore[union-attr]

    assert len(fake.downloads) == 1 and fake.stderr.getvalue() == notice


def test_ensure_model_uses_the_configured_cache_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)

    assert ensure_model() == _snapshot(cache_dir)
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(tmp_path / "elsewhere"))
    reset_settings_caches()
    assert ensure_model() == _snapshot(tmp_path / "elsewhere")


def test_ensure_model_refuses_a_wrong_file_and_an_unknown_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    (_prime_cache(cache_dir) / _MODEL_FILE).write_bytes(b"planted")

    with pytest.raises(LocalModelError, match=_REMEDY):
        ensure_model(cache_dir)
    assert fake.downloads == []

    _no_home(monkeypatch)
    with pytest.raises(LocalModelError, match="has no home directory"):
        ensure_model()


def test_ensure_model_offline_without_a_cache_raises_the_download_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_fastembed(monkeypatch)
    cache_dir = _use_provider(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    with pytest.raises(OSError, match="cannot find"):
        ensure_model(cache_dir)
    assert not cache_dir.exists()


@pytest.mark.parametrize("provider", ["remote", "local", "fake", "none"])
def test_the_four_provider_values_are_accepted(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", provider)
    assert MemorySettings().memory_embedding_provider == provider


@pytest.mark.parametrize("value", ["onnx", "Local", " remote", "local-onnx", "remote2"])
def test_unknown_provider_is_a_config_error(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", value)
    with pytest.raises(ValidationError) as caught:
        MemorySettings()
    message = str(caught.value)
    assert "MEMORY_EMBEDDING_PROVIDER must be one of remote, local, fake, none" in message
    assert f"got {value!r}" in message


def test_the_provider_message_does_not_unhide_the_input_of_other_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_SERVICE_PORT", "not-a-port-number")
    with pytest.raises(ValidationError) as caught:
        MemorySettings()
    assert "not-a-port-number" not in str(caught.value)


def test_an_empty_provider_value_keeps_the_remote_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "")
    assert MemorySettings().memory_embedding_provider == "remote"


def test_remote_default_is_unchanged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    monkeypatch.delenv("MEMORY_EMBEDDING_PROVIDER", raising=False)
    monkeypatch.setenv("MEMORY_EMBEDDER_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    reset_settings_caches()

    assert get_memory_settings().memory_embedding_provider == "remote"
    assert isinstance(get_embedder(), embedder_client.RemoteEmbedder)
    assert current_embedder_model() is None
    assert fake.events == [] and fake.constructed == []


def test_remote_without_a_url_still_fails_open_to_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install_fake_fastembed(monkeypatch)
    monkeypatch.delenv("MEMORY_EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("MEMORY_EMBEDDER_URL", raising=False)
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    reset_settings_caches()

    assert get_embedder() is None
    assert fake.events == []


_DEFAULT_PATH_PROBE = r"""
import importlib.abc
import sys

attempts = []


class Spy(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"fastembed", "huggingface_hub", "onnxruntime"}:
            attempts.append(name)
        return None


sys.meta_path.insert(0, Spy())
from memtrunk_memory.clients.embedder_client import get_embedder

embedder = get_embedder()
print(type(embedder).__name__)
loaded = sorted(m for m in sys.modules if m.split(".")[0] in {"fastembed", "huggingface_hub"})
print(attempts, loaded)
"""


def test_default_settings_never_import_fastembed(tmp_path: Path) -> None:
    """A fresh interpreter on the default provider with a URL set resolves the remote embedder
    and never even looks for ``fastembed``, ``huggingface_hub`` or ``onnxruntime``."""
    env = {
        "PATH": "/usr/bin:/bin",
        "MEMTRUNK_CONFIG_DIR": str(tmp_path),
        "MEMORY_EMBEDDER_URL": "http://127.0.0.1:9",
        "MEMTRUNK_MEMORY_EXTENSIONS": "off",
    }
    result = subprocess.run(
        [sys.executable, "-I", "-c", _DEFAULT_PATH_PROBE],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["RemoteEmbedder", "[] []"]
