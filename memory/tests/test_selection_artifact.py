"""The selection artifact loader: strict parse, pin registry, stamp and encoder constants."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import memtrunk_memory
from memtrunk_memory.clients.local_embedder import (
    LOCAL_MODEL_FILES,
    LOCAL_MODEL_NAME,
    LOCAL_MODEL_SPEC,
)
from memtrunk_memory.shared import selection_artifact as art
from memtrunk_memory.shared.selection_scoring import SelectionError
from tests.selection_stub import STUB_THRESHOLD, build_stub, canonical_bytes, needs_numpy, stub_pin

Mutation = Callable[[dict[str, Any]], None]


@pytest.fixture(scope="module")
def stub() -> dict[str, Any]:
    return build_stub()


@pytest.fixture(scope="module")
def stub_data(stub: dict[str, Any]) -> bytes:
    return canonical_bytes(stub)


def decode(data: bytes) -> Any:
    return art.decode_artifact(data, hashlib.sha256(data).hexdigest(), len(data))


def mutated(stub: dict[str, Any], mutation: Mutation) -> bytes:
    clone = copy.deepcopy(stub)
    mutation(clone)
    return canonical_bytes(clone)


@needs_numpy
def test_stub_loads_with_its_own_pin(stub: dict[str, Any], stub_data: bytes) -> None:
    model = art.decode_artifact(stub_data, *stub_pin(stub))
    assert model.threshold == STUB_THRESHOLD
    assert model.w_mat.shape == (384, 384)
    assert model.mean.shape == (108,)


def _set(path: tuple[str, ...], value: Any) -> Mutation:
    def mutation(artifact: dict[str, Any]) -> None:
        node = artifact
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return mutation


def _drop(path: tuple[str, ...]) -> Mutation:
    def mutation(artifact: dict[str, Any]) -> None:
        node = artifact
        for key in path[:-1]:
            node = node[key]
        del node[path[-1]]

    return mutation


REJECTED: dict[str, Mutation] = {
    "string scalar": _set(("adapter", "a"), "1.5"),
    "string in vector": _set(("head", "bias"), ["0.25"]),
    "bool scalar": _set(("head", "alpha"), True),
    "null scalar": _set(("head", "bias"), None),
    "string in matrix": lambda a: a["head"]["W1u"][0].__setitem__(0, "0.5"),
    "huge integer": _set(("head", "alpha"), 2**60),
    "over the coefficient limit": _set(("head", "alpha"), 1e4),
    "unknown top key": _set(("note",), 1.0),
    "unknown adapter key": _set(("adapter", "dim"), 384),
    "unknown head key": _set(("head", "columns"), [1.0]),
    "missing head key": _drop(("head", "bOut")),
    "missing threshold": _drop(("threshold",)),
    "format two": _set(("format",), 2),
    "format as float": _set(("format",), 1.0),
    "format as bool": _set(("format",), True),
    "format missing": _drop(("format",)),
    "format as string": _set(("format",), "1"),
    "threshold zero": _set(("threshold",), 0.0),
    "threshold one": _set(("threshold",), 1.0),
    "threshold negative": _set(("threshold",), -0.5),
    "scalar as list": _set(("head", "alpha"), [1.0]),
    "head as list": _set(("head",), [1.0]),
    "calibration slope below the floor": _set(("head", "calA"), 0.01),
    "blend above one": _set(("head", "calBlend"), 1.5),
    "blend below zero": _set(("head", "calBlend"), -0.5),
}

REJECTED_BY_SHAPE: dict[str, Mutation] = {
    "adapter weights too short": lambda a: a["adapter"]["w"].pop(),
    "adapter weights nested": _set(("adapter", "w"), [[0.0] * 384] * 384),
    "matrix with a short row": lambda a: a["head"]["W1u"].pop(),
    "matrix with a ragged row": lambda a: a["head"]["W2v"][3].pop(),
    "vector too short": lambda a: a["head"]["mean"].pop(),
    "non-positive den": lambda a: a["head"]["den"].__setitem__(5, 0.0),
    "knots out of range": lambda a: a["head"]["calY"].__setitem__(63, 1.5),
    "knots decrease": lambda a: a["head"]["calX"].__setitem__(10, 0.0),
    "knot lengths differ": lambda a: a["head"]["calY"].pop(),
    "single knot": lambda a: a["head"].update(calX=[0.5], calY=[0.5]),
    "too few knots": lambda a: [a["head"]["calX"].pop(), a["head"]["calY"].pop()],
    "too many knots": lambda a: [a["head"]["calX"].append(1.0), a["head"]["calY"].append(1.0)],
}


@pytest.mark.parametrize("name", REJECTED)
def test_rejects_malformed_artifact(stub: dict[str, Any], name: str) -> None:
    with pytest.raises(SelectionError):
        decode(mutated(stub, REJECTED[name]))


@needs_numpy
@pytest.mark.parametrize("name", REJECTED_BY_SHAPE)
def test_rejects_a_wrong_shape(stub: dict[str, Any], name: str) -> None:
    with pytest.raises(SelectionError):
        decode(mutated(stub, REJECTED_BY_SHAPE[name]))


def test_a_valid_artifact_without_numpy_is_refused_with_a_reason(
    stub: dict[str, Any], stub_data: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing() -> Any:
        raise ImportError("numpy")

    monkeypatch.setattr(art, "numpy_module", missing)
    with pytest.raises(SelectionError, match="numpy"):
        art.decode_artifact(stub_data, *stub_pin(stub))


@pytest.mark.parametrize(
    ("token", "replacement"),
    [
        (b'"alpha":1.0', b'"alpha":NaN'),
        (b'"alpha":1.0', b'"alpha":Infinity'),
        (b'"alpha":1.0', b'"alpha":-Infinity'),
        (b'"alpha":1.0', b'"alpha":1e999'),
        (b'{"adapter"', b'{"format":1,"adapter"'),
        (b'{"adapter"', b'{"adapter":{},"adapter"'),
    ],
)
def test_rejects_raw_json_forms(stub_data: bytes, token: bytes, replacement: bytes) -> None:
    assert token in stub_data
    with pytest.raises(SelectionError):
        decode(stub_data.replace(token, replacement, 1))


@pytest.mark.parametrize(
    "data",
    [
        b"not json",
        b"[1.0]",
        b"{}",
        b"[" * 100_000 + b"]" * 100_000,
        b'{"format":1,"threshold":0.5}\xff',
        b"\xff\xfe",
    ],
)
def test_rejects_non_artifact_bytes(data: bytes) -> None:
    with pytest.raises(SelectionError):
        decode(data)


def test_rejects_empty_and_oversize_bytes() -> None:
    with pytest.raises(SelectionError, match="size"):
        art.decode_artifact(b"", hashlib.sha256(b"").hexdigest(), 0)
    big = b" " * (art.MAX_ARTIFACT_BYTES + 1)
    with pytest.raises(SelectionError, match="size"):
        decode(big)


def test_rejects_wrong_hash_and_wrong_size(stub_data: bytes) -> None:
    digest = hashlib.sha256(stub_data).hexdigest()
    with pytest.raises(SelectionError, match="checksum"):
        art.decode_artifact(stub_data, hashlib.sha256(b"other").hexdigest(), len(stub_data))
    with pytest.raises(SelectionError, match="size"):
        art.decode_artifact(stub_data, digest, len(stub_data) + 1)


@needs_numpy
def test_type_walk_is_the_guard_for_leaf_types(
    stub: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    string_data = mutated(stub, _set(("adapter", "a"), "1.5"))
    bool_data = mutated(stub, _set(("head", "alpha"), True))
    for data in (string_data, bool_data):
        with pytest.raises(SelectionError):
            decode(data)
    monkeypatch.setattr(art, "_walk", lambda value: None)
    for data in (string_data, bool_data):
        assert decode(data).threshold == STUB_THRESHOLD


def test_the_stub_is_not_in_the_real_registry_so_it_never_loads(
    stub: dict[str, Any], stub_data: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(art, "bundled_directory", lambda: tmp_path / "no-package-data")
    assert stub_pin(stub)[0] not in art.SELECTION_ARTIFACTS
    path = tmp_path / "stub.json"
    path.write_bytes(stub_data)
    with pytest.raises(SelectionError, match="unregistered"):
        art.load_artifact(path)
    assert art.installed_artifact(tmp_path) is None


@needs_numpy
def test_load_artifact_needs_a_registered_hash_and_size(
    stub: dict[str, Any], stub_data: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest, size = stub_pin(stub)
    path = tmp_path / "stub.json"
    path.write_bytes(stub_data)
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {digest: size})
    assert art.load_artifact(path).threshold == STUB_THRESHOLD
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {digest: size + 1})
    with pytest.raises(SelectionError, match="size"):
        art.load_artifact(path)
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {digest: size})
    path.write_bytes(stub_data.replace(b'"alpha":1.0', b'"alpha":2.0'))
    with pytest.raises(SelectionError, match="unregistered"):
        art.load_artifact(path)


def test_installed_artifact_hashes_once_then_trusts_the_stamp(
    stub: dict[str, Any], stub_data: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest, size = stub_pin(stub)
    path = tmp_path / f"{digest}.json"
    path.write_bytes(stub_data)
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {digest: size})
    assert art.installed_artifact(tmp_path) == path
    assert (tmp_path / "verified.json").exists()

    def refuse(_: Path) -> str:
        raise AssertionError("the stamp must skip the hash")

    monkeypatch.setattr(art, "_file_sha256", refuse)
    assert art.installed_artifact(tmp_path) == path


def test_installed_artifact_rejects_changed_and_missing_files(
    stub: dict[str, Any], stub_data: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest, size = stub_pin(stub)
    path = tmp_path / f"{digest}.json"
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {digest: size})
    assert art.installed_artifact(tmp_path) is None
    path.write_bytes(stub_data)
    assert art.installed_artifact(tmp_path) == path
    changed = bytearray(stub_data)
    changed[100] ^= 1
    path.write_bytes(bytes(changed))
    os.utime(path, ns=(1, 1))
    assert art.installed_artifact(tmp_path) is None
    assert json_stamp(tmp_path) == {}


def json_stamp(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "verified.json").read_text())


def test_artifact_directory_sits_below_the_cache(tmp_path: Path) -> None:
    assert art.artifact_directory(str(tmp_path)) == tmp_path / "selection"


def test_encoder_constants_equal_the_pinned_local_embedder() -> None:
    assert art.ENCODER_NAME == LOCAL_MODEL_NAME
    assert art.ENCODER_ONNX_SHA256 == LOCAL_MODEL_FILES[LOCAL_MODEL_SPEC["model_file"]]["sha256"]


def test_the_only_large_json_file_in_the_package_is_the_registered_artifact() -> None:
    package = Path(memtrunk_memory.__file__).parent
    large = {path for path in package.rglob("*.json") if path.stat().st_size >= 1 << 20}
    assert large == {
        package / "selection_data" / f"{digest}.json" for digest in art.SELECTION_ARTIFACTS
    }
