"""Parity of the embedding provider ``local`` of the memory package with this service.

``memory/memtrunk_memory/clients/local_embedder.py`` copies the model entry, the tokenizer limit
and the ONNX options of ``embedder_service/models.py``, because the memory package cannot import
this service. The static tests below compare the two sources without importing the memory
package, so the embedder job of the CI runs them. They skip when the memory directory is absent.

The test marked ``network`` runs the real model on both sides. It downloads about 158 MB and
starts a ``python -m embedder_service`` process. It skips itself unless the environment variable
``MEMTRUNK_RUN_NETWORK_TESTS=1`` is set, so a ``-m`` option of the user cannot start it by
accident. Run it with ``MEMTRUNK_RUN_NETWORK_TESTS=1 python -m pytest -m network``. Set
``MEMTRUNK_PARITY_CACHE_DIR`` to reuse a model cache that only you can write.
"""

from __future__ import annotations

import ast
import math
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

_EMBEDDER_DIR = Path(__file__).resolve().parents[1]
_SERVICE_MODELS = _EMBEDDER_DIR / "embedder_service" / "models.py"
_SERVICE_CONFIG = _EMBEDDER_DIR / "embedder_service" / "config.py"
_LOCAL_EMBEDDER = (
    _EMBEDDER_DIR.parent / "memory" / "memtrunk_memory" / "clients" / "local_embedder.py"
)

_needs_memory_dir = pytest.mark.skipif(
    not _LOCAL_EMBEDDER.is_file(), reason="the memory directory is not next to the embedder"
)


def _top_level_value(source: str, name: str) -> ast.expr:
    for node in ast.parse(source).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == name:
            assert node.value is not None
            return node.value
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == name for t in node.targets
        ):
            return node.value
    raise AssertionError(f"no top-level assignment of {name}")


def _top_level_literal(source: str, name: str) -> Any:
    return ast.literal_eval(_top_level_value(source, name))


def _settings_default(name: str) -> Any:
    """The default of a field of the ``Settings`` class: a literal, or ``Field(default=...)``."""
    tree = ast.parse(_SERVICE_CONFIG.read_text())
    settings = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Settings")
    for node in settings.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == name:
            assert node.value is not None
            if isinstance(node.value, ast.Call):
                return ast.literal_eval(
                    next(kw.value for kw in node.value.keywords if kw.arg == "default")
                )
            return ast.literal_eval(node.value)
    raise AssertionError(f"no Settings field {name}")


def _service_entry() -> dict[str, Any]:
    registry = _top_level_literal(_SERVICE_MODELS.read_text(), "_CUSTOM_EMBEDDING_MODELS")
    return registry[_settings_default("memory_embedding_model")]


def diff_entries(local: dict[str, Any], service: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Each key whose value differs between the two entries, as ``key: (local, service)``."""
    return {
        key: (local.get(key), service.get(key))
        for key in sorted(local.keys() | service.keys())
        if local.get(key) != service.get(key)
    }


@_needs_memory_dir
def test_local_model_name_is_the_service_default() -> None:
    source = _LOCAL_EMBEDDER.read_text()
    assert _top_level_literal(source, "LOCAL_MODEL_NAME") == _settings_default(
        "memory_embedding_model"
    )


@_needs_memory_dir
def test_local_registry_entry_equals_the_service_entry() -> None:
    local = _top_level_literal(_LOCAL_EMBEDDER.read_text(), "LOCAL_MODEL_SPEC")

    assert diff_entries(local, _service_entry()) == {}
    assert set(local) == {"hf", "revision", "model_file", "dim", "pooling", "normalization"}


@_needs_memory_dir
def test_local_dimension_equals_the_service_dimension() -> None:
    local = _top_level_literal(_LOCAL_EMBEDDER.read_text(), "LOCAL_MODEL_SPEC")
    assert local["dim"] == _settings_default("memory_embedding_dim")


def _local_files() -> dict[str, dict[str, Any]]:
    return _top_level_literal(_LOCAL_EMBEDDER.read_text(), "LOCAL_MODEL_FILES")


@_needs_memory_dir
def test_local_pins_cover_the_model_file_and_are_well_formed() -> None:
    spec = _top_level_literal(_LOCAL_EMBEDDER.read_text(), "LOCAL_MODEL_SPEC")
    files = _local_files()

    assert {spec["model_file"], "tokenizer.json"} <= set(files)
    for pin in files.values():
        assert re.fullmatch(r"[0-9a-f]{64}", pin["sha256"])
        assert isinstance(pin["size"], int) and pin["size"] > 0
        assert set(pin) == {"sha256", "size"}


@_needs_memory_dir
def test_the_service_pins_no_file_hashes_yet() -> None:
    """The service downloads the model without a hash check. When it starts to pin hashes, this
    test fails: compare them with ``LOCAL_MODEL_FILES`` here and then remove this test."""
    assert "sha256" not in _SERVICE_MODELS.read_text().lower()


@_needs_memory_dir
def test_local_revision_is_a_full_commit_sha() -> None:
    local = _top_level_literal(_LOCAL_EMBEDDER.read_text(), "LOCAL_MODEL_SPEC")
    assert re.fullmatch(r"[0-9a-f]{40}", local["revision"])


@_needs_memory_dir
def test_local_tokenizer_limit_and_batch_size_equal_the_service_defaults() -> None:
    source = _LOCAL_EMBEDDER.read_text()
    assert _top_level_literal(source, "MAX_SEQ_LEN") == _settings_default("embedder_max_seq_len")
    assert _top_level_literal(source, "ONNX_BATCH_SIZE") == _settings_default(
        "embedder_onnx_batch_size"
    )


@_needs_memory_dir
def test_both_sides_turn_the_cpu_memory_arena_off() -> None:
    service = ast.parse(_SERVICE_MODELS.read_text())
    local = ast.parse(_LOCAL_EMBEDDER.read_text())
    service_off = any(
        isinstance(node, ast.Dict)
        and any(
            isinstance(k, ast.Constant)
            and k.value == "enable_cpu_mem_arena"
            and isinstance(v, ast.Constant)
            and v.value is False
            for k, v in zip(node.keys, node.values, strict=True)
        )
        for node in ast.walk(service)
    )
    local_off = any(
        isinstance(node, ast.keyword)
        and node.arg == "enable_cpu_mem_arena"
        and isinstance(node.value, ast.Constant)
        and node.value.value is False
        for node in ast.walk(local)
    )
    assert service_off and local_off


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("hf", "hotchpotch/another-repository"),
        ("revision", "0" * 40),
        ("model_file", "onnx/model.onnx"),
        ("dim", 768),
        ("pooling", "CLS"),
        ("normalization", False),
    ],
)
def test_the_comparison_fails_when_one_field_differs(field: str, changed: Any) -> None:
    entry = {
        "hf": "hotchpotch/bekko-embedding-v1-a25m",
        "revision": "44f0b8af0f487acd0ccf1a7cb7ae7a29a6dfc09c",
        "model_file": "onnx/model_quint8_avx2_not_recommended.onnx",
        "dim": 384,
        "pooling": "MEAN",
        "normalization": True,
    }
    assert diff_entries(entry, dict(entry)) == {}

    assert set(diff_entries({**entry, field: changed}, entry)) == {field}


def test_the_comparison_fails_when_a_key_is_added_or_missing() -> None:
    entry = {"hf": "a", "dim": 384}
    assert set(diff_entries({**entry, "extra": 1}, entry)) == {"extra"}
    assert set(diff_entries({"hf": "a"}, entry)) == {"dim"}


@_needs_memory_dir
def test_a_changed_revision_in_the_local_source_fails_the_comparison() -> None:
    source = _LOCAL_EMBEDDER.read_text()
    service = _service_entry()
    mutated = source.replace(service["revision"], "0" * 40)
    assert mutated != source

    local = _top_level_literal(mutated, "LOCAL_MODEL_SPEC")

    assert set(diff_entries(local, service)) == {"revision"}


_TEXTS = [
    "The deployment uses PostgreSQL 16 behind PgBouncer.",
    "Which editor does the user prefer for Python work?",
    "a",
    "Zażółć gęślą jaźń, naïve café, 東京タワーの高さは何メートルですか。",
    "def merge(left: list[int], right: list[int]) -> list[int]:\n    return sorted(left + right)",
    " ".join(f"token{i} appears in the long passage of the parity test." for i in range(120)),
    *(f"memory number {i}: the user changed the setting named option_{i}." for i in range(14)),
]
# Both sides ran the same ONNX session on one host and produced bit-identical vectors (maximum
# absolute difference 0). The bound leaves room for float noise from another thread count or CPU.
_MAX_ABS_DIFF = 1e-6
_MIN_COSINE = 1 - 1e-6


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_until_loaded(client: httpx.Client, process: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        assert process.poll() is None, "the embedder service exited before it loaded the model"
        try:
            if client.get("/healthz").json().get("embedder"):
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise AssertionError("the embedder service did not load the model in 900 seconds")


@pytest.mark.network
@pytest.mark.skipif(
    os.environ.get("MEMTRUNK_RUN_NETWORK_TESTS") != "1",
    reason="downloads the model: set MEMTRUNK_RUN_NETWORK_TESTS=1",
)
def test_local_and_service_return_the_same_vectors(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    pytest.importorskip("memtrunk_memory")
    from memtrunk_memory.clients.local_embedder import LOCAL_MODEL_NAME, LocalEmbedder

    cache_dir = Path(
        os.environ.get("MEMTRUNK_PARITY_CACHE_DIR") or tmp_path_factory.mktemp("parity-cache")
    )
    port = _free_port()
    env = {
        **os.environ,
        "MEMORY_EMBEDDING_PROVIDER": "onnx",
        "MEMORY_RERANKER_PROVIDER": "none",
        "MEMORY_EMBEDDER_AUTH_TOKEN": "",
        "FASTEMBED_CACHE_PATH": str(cache_dir),
        "EMBEDDER_SERVICE_PORT": str(port),
        "HOST": "127.0.0.1",
    }
    process = subprocess.Popen([sys.executable, "-m", "embedder_service"], env=env)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120) as client:
            _wait_until_loaded(client, process)
            response = client.post("/embed", json={"texts": _TEXTS}).json()
            queries = [client.post("/embed", json={"texts": [t]}).json() for t in _TEXTS[:6]]
    finally:
        process.terminate()
        process.wait(timeout=30)

    assert response["model"] == LOCAL_MODEL_NAME
    assert response["dim"] == 384
    for threads in (0, 1, 2):
        local = LocalEmbedder(cache_dir, threads)
        pairs = list(zip(local.embed_documents(_TEXTS), response["embeddings"], strict=True))
        pairs += [(local.embed_query(t), q["embeddings"][0]) for t, q in zip(_TEXTS, queries)]
        assert len(pairs) == len(_TEXTS) + 6
        worst = 0.0
        for ours, theirs in pairs:
            assert len(ours) == len(theirs) == 384
            worst = max(worst, max(abs(a - b) for a, b in zip(ours, theirs, strict=True)))
            dot = sum(a * b for a, b in zip(ours, theirs, strict=True))
            norm = math.sqrt(sum(a * a for a in ours)) * math.sqrt(sum(b * b for b in theirs))
            assert dot / norm >= _MIN_COSINE
        print(f"parity: threads={threads} max abs difference {worst:.3e} over {len(pairs)} vectors")
        assert worst <= _MAX_ABS_DIFF
