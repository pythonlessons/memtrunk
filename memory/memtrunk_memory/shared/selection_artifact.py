"""The selection artifact: a JSON file of numbers, its pin registry and its strict loader.

The file is untrusted input. The loader reads it once, hashes those bytes, finds the hash in
``SELECTION_ARTIFACTS`` and only then parses. The parse accepts numbers and lists of numbers. A
string, a boolean, a null, NaN, an infinity, a repeated key, an unknown key or a wrong length is a
``SelectionError``. The loader never runs anything from the file. It needs ``numpy``.

Format 1 is one JSON object with exactly these fields. A name such as ``adapter.a`` is the key
``a`` inside the object ``adapter``. A matrix is a list of rows. Each length is exact.

- ``format``: the integer 1.
- ``threshold``: one number, above 0 and below 1.
- ``adapter.w``: 147456 numbers, the 384 by 384 adapter matrix, row by row.
- ``adapter.a``, ``adapter.b``, ``adapter.plattA``, ``adapter.plattB``: one number each.
- ``head.mean`` and ``head.den``: 108 numbers each. Each ``den`` number is above 0.
- ``head.W1u`` and ``head.W1v``: 108 rows of 64 numbers each.
- ``head.b1u`` and ``head.b1v``: 64 numbers each.
- ``head.W2u`` and ``head.W2v``: 64 rows of 32 numbers each.
- ``head.b2u`` and ``head.b2v``: 32 numbers each.
- ``head.wOut``: 32 numbers.
- ``head.bOut``, ``head.alpha``, ``head.beta``, ``head.bias``: one number each.
- ``head.calA``: one number, at least 0.05. ``head.calB``: one number.
- ``head.calBlend``: one number from 0 to 1.
- ``head.calX`` and ``head.calY``: 64 numbers each, from 0 to 1, never decreasing.

Where the loader looks. A registered artifact file is named ``<sha256>.json``, and the name comes
from the registry, never from a directory listing. The loader checks two places, in this order.

1. The operator directory ``<model cache>/selection``. An operator who puts a file here pins a
   registered generation of their choice, so this place wins.
2. The package data directory ``selection_data`` inside the package, which ships in the wheel.
   The package reads it through ``importlib.resources`` and never downloads anything.

An operator file of any registered generation beats a bundled file of another generation. Every
file must have a registered hash. A file in either place is hashed and size-checked against the
registry before it loads. A file that fails the check is skipped. The stamp file ``verified.json``
always sits in the operator directory, because the package directory can be read-only. A new
generation of the file needs a new release of the package.

This module imports nothing from another sub-package.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import math
import os
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, NoReturn

from .selection_scoring import (
    EMBEDDING_DIM,
    FEATURE_WIDTH,
    MAX_NUMBER,
    SelectionError,
    SelectionModel,
    numpy_module,
)

FORMAT: Final = 1
MAX_ARTIFACT_BYTES: Final = 8 * 1024 * 1024
ENCODER_NAME: Final = "hotchpotch/bekko-embedding-v1-a25m-quint8"
# The adapter matrix only matches vectors of this encoder file. A test ties the hash to the pin in
# clients/local_embedder.py, so a pin change forces a review of the adapter and of any artifact.
ENCODER_ONNX_SHA256: Final = "0048a14dfdc9adc105920810e4faa467ce66b5311f863ebb5e22cf4842e09c3b"

_WEIGHT_LIMIT = 1e6
_COEFFICIENT_LIMIT = 1e3
_STATISTIC_LIMIT = 1e12
_KNOTS = 64
_HIDDEN_1 = 64
_HIDDEN_2 = 32
_MIN_CAL_SLOPE = 0.05
_STAMP_NAME = "verified.json"
_BUNDLED_NAME = "selection_data"
_OPERATOR: Final = "operator file"
_BUNDLED: Final = "bundled"

_TOP_FIELDS = frozenset({"format", "threshold", "adapter", "head"})
_ADAPTER_FIELDS = frozenset({"w", "a", "b", "plattA", "plattB"})
_HEAD_FIELDS = frozenset(
    {
        "mean",
        "den",
        "W1u",
        "W1v",
        "b1u",
        "b1v",
        "W2u",
        "W2v",
        "b2u",
        "b2v",
        "wOut",
        "bOut",
        "alpha",
        "beta",
        "bias",
        "calA",
        "calB",
        "calBlend",
        "calX",
        "calY",
    }
)

SELECTION_ARTIFACTS: Final[Mapping[str, int]] = MappingProxyType(
    {"490ea04ba831bc980c4eed646ef6e026fae7c5ffc183e4976efc30efcc8c229e": 3535881}
)


def _fail(reason: str) -> NoReturn:
    raise SelectionError(reason)


def _require(ok: bool, reason: str) -> None:
    if not ok:
        _fail(reason)


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    _require(len(set(keys)) == len(keys), "schema")
    return dict(pairs)


def _reject_constant(_: str) -> NoReturn:
    _fail("numeric")


def _walk(value: Any) -> None:
    """Accept only dictionaries with string keys, lists, and finite integers and floats."""
    kind = type(value)
    if kind is dict:
        for key, item in value.items():
            _require(type(key) is str, "schema")
            _walk(item)
    elif kind is list:
        for item in value:
            _walk(item)
    elif kind is int:
        _require(abs(value) <= MAX_NUMBER, "numeric")
    else:
        _require(kind is float and math.isfinite(value), "schema")


def _closed(value: Any, fields: frozenset[str]) -> dict[str, Any]:
    _require(type(value) is dict and value.keys() == fields, "schema")
    return value


def _scalar(value: Any, limit: float) -> float:
    number = float(value)
    _require(abs(number) <= limit, "numeric")
    return number


def _array(value: Any, shape: tuple[int, ...], limit: float) -> Any:
    np = numpy_module()
    array = np.asarray(value, dtype=np.float64)
    _require(array.shape == shape, "schema")
    _require(bool(np.isfinite(array).all()) and float(np.abs(array).max()) <= limit, "numeric")
    return array


def _curve(x: Any, y: Any) -> tuple[Any, Any]:
    np = numpy_module()
    xs, ys = _array(x, (_KNOTS,), 1.0), _array(y, (_KNOTS,), 1.0)
    _require(
        float(xs.min()) >= 0.0
        and float(ys.min()) >= 0.0
        and bool((np.diff(xs) >= 0.0).all())
        and bool((np.diff(ys) >= 0.0).all()),
        "schema",
    )
    return xs, ys


def _model(raw: Any) -> SelectionModel:
    top = _closed(raw, _TOP_FIELDS)
    _require(type(top["format"]) is int and top["format"] == FORMAT, "format")
    threshold = _scalar(top["threshold"], 1.0)
    _require(0.0 < threshold < 1.0, "numeric")
    adapter = _closed(top["adapter"], _ADAPTER_FIELDS)
    head = _closed(top["head"], _HEAD_FIELDS)
    limit = _COEFFICIENT_LIMIT
    adapter_a, adapter_b, adapter_scale, adapter_shift = (
        _scalar(adapter[name], _WEIGHT_LIMIT) for name in ("a", "b", "plattA", "plattB")
    )
    b_out, alpha, beta, bias, cal_a, cal_b, cal_blend = (
        _scalar(head[name], limit)
        for name in ("bOut", "alpha", "beta", "bias", "calA", "calB", "calBlend")
    )
    _require(cal_a >= _MIN_CAL_SLOPE and 0.0 <= cal_blend <= 1.0, "numeric")
    np = numpy_module()
    den = _array(head["den"], (FEATURE_WIDTH,), _STATISTIC_LIMIT)
    _require(bool((den > 0.0).all()), "numeric")
    cal_x, cal_y = _curve(head["calX"], head["calY"])
    flat_w = _array(adapter["w"], (EMBEDDING_DIM * EMBEDDING_DIM,), _WEIGHT_LIMIT)
    return SelectionModel(
        threshold=threshold,
        adapter_a=adapter_a,
        adapter_b=adapter_b,
        adapter_scale=adapter_scale,
        adapter_shift=adapter_shift,
        w_mat=np.ascontiguousarray(flat_w.reshape(EMBEDDING_DIM, EMBEDDING_DIM)),
        mean=_array(head["mean"], (FEATURE_WIDTH,), _STATISTIC_LIMIT),
        den=den,
        w1u=_array(head["W1u"], (FEATURE_WIDTH, _HIDDEN_1), limit),
        b1u=_array(head["b1u"], (_HIDDEN_1,), limit),
        w1v=_array(head["W1v"], (FEATURE_WIDTH, _HIDDEN_1), limit),
        b1v=_array(head["b1v"], (_HIDDEN_1,), limit),
        w2u=_array(head["W2u"], (_HIDDEN_1, _HIDDEN_2), limit),
        b2u=_array(head["b2u"], (_HIDDEN_2,), limit),
        w2v=_array(head["W2v"], (_HIDDEN_1, _HIDDEN_2), limit),
        b2v=_array(head["b2v"], (_HIDDEN_2,), limit),
        w_out=_array(head["wOut"], (_HIDDEN_2,), limit),
        b_out=b_out,
        alpha=alpha,
        beta=beta,
        bias=bias,
        cal_a=cal_a,
        cal_b=cal_b,
        cal_blend=cal_blend,
        cal_x=cal_x,
        cal_y=cal_y,
    )


def decode_artifact(data: bytes, expected_sha256: str, expected_size: int) -> SelectionModel:
    """Validate the bytes of one artifact against its hash and size, and compile it for scoring."""
    _require(0 < len(data) <= MAX_ARTIFACT_BYTES and len(data) == expected_size, "size")
    _require(hashlib.sha256(data).hexdigest() == expected_sha256, "checksum")
    try:
        raw = json.loads(
            data.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_reject_constant
        )
        _walk(raw)
        return _model(raw)
    except SelectionError:
        raise
    except ImportError:
        raise SelectionError("numpy") from None
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError, OverflowError):
        raise SelectionError("schema") from None


def load_artifact(path: Path) -> SelectionModel:
    """Load the artifact file at ``path`` when its hash is in ``SELECTION_ARTIFACTS``."""
    with path.open("rb") as handle:
        data = handle.read(MAX_ARTIFACT_BYTES + 1)
    digest = hashlib.sha256(data).hexdigest()
    if (size := SELECTION_ARTIFACTS.get(digest)) is None:
        _fail("unregistered")
    return decode_artifact(data, digest, size)


def artifact_directory(cache_dir: str) -> Path | None:
    """The directory that holds artifact files, below the model cache. None without a home."""
    try:
        return Path(cache_dir).expanduser() / "selection"
    except RuntimeError:
        return None


def bundled_directory() -> Path | None:
    """The package data directory for artifact files. None when the package is not on a disk.

    A missing directory is not an error.
    """
    folder = resources.files(__name__.partition(".")[0]) / _BUNDLED_NAME
    return folder if isinstance(folder, Path) else None


def artifact_source(path: Path) -> Literal["bundled", "operator file"]:
    """Where an artifact file that ``installed_artifact`` returned came from."""
    return _BUNDLED if path.parent == bundled_directory() else _OPERATOR


def _places(directory: Path) -> list[tuple[str, Path]]:
    """The places to search in lookup order: the operator directory, then the bundled one."""
    places = [(_OPERATOR, directory)]
    if (bundled := bundled_directory()) is not None:
        places.append((_BUNDLED, bundled))
    return places


def numpy_importable() -> bool:
    return importlib.util.find_spec("numpy") is not None


def artifact_ready(cache_dir: str) -> bool:
    """True when a registered artifact file is installed and ``numpy`` is importable."""
    return (
        numpy_importable()
        and (directory := artifact_directory(cache_dir)) is not None
        and installed_artifact(directory) is not None
    )


def _read_stamp(directory: Path) -> dict[str, Any]:
    with contextlib.suppress(OSError, ValueError):
        stamp = json.loads((directory / _STAMP_NAME).read_text())
        if isinstance(stamp, dict):
            return stamp
    return {}


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def installed_artifact(directory: Path) -> Path | None:
    """The first registered artifact file whose bytes match their hash, or None.

    The search runs in the operator ``directory`` first and in the bundled directory second.
    A file whose size, modification time and inode match the stamp of an earlier check skips the
    hash. A stamp entry names its place, so the stamp of one file never vouches for a file in
    another place. The stamp only answers "is it installed". ``load_artifact`` hashes again.
    The stamp goes into ``directory``. The function creates ``directory`` only below an existing
    model cache.
    """
    stamp = _read_stamp(directory)
    verified: dict[str, list[int]] = {}
    found: Path | None = None
    for place, folder in _places(directory):
        for digest, size in SELECTION_ARTIFACTS.items():
            path = folder / f"{digest}.json"
            key = f"{place}:{digest}"
            try:
                info = path.stat()
                seen = [info.st_size, info.st_mtime_ns, info.st_ino]
                if stamp.get(key) != seen and (
                    info.st_size != size or _file_sha256(path) != digest
                ):
                    continue
            except OSError:
                continue
            verified[key] = seen
            found = found or path
    if verified != stamp:
        with contextlib.suppress(OSError):
            if directory.parent.is_dir():
                directory.mkdir(mode=0o700, exist_ok=True)
                partial = directory / f"{_STAMP_NAME}.partial"
                partial.write_text(json.dumps(verified))
                os.replace(partial, directory / _STAMP_NAME)
    return found


def peek_artifact(directory: Path) -> tuple[str, bool] | None:
    """The hash of the first registered artifact file and whether it is ready.

    The search order is the one of ``installed_artifact``: the operator ``directory``, then the
    bundled directory. The check reads no artifact bytes and writes nothing. It looks at the
    registry, the size of the file and the stamp. The file counts as ready when the stamp vouches
    for its size, modification time and inode and ``numpy`` is importable. A file that no check
    has stamped yet is present but not ready.
    """
    stamp = _read_stamp(directory)
    for place, folder in _places(directory):
        for digest, size in SELECTION_ARTIFACTS.items():
            with contextlib.suppress(OSError):
                info = (folder / f"{digest}.json").stat()
                if info.st_size == size:
                    seen = [info.st_size, info.st_mtime_ns, info.st_ino]
                    return digest, stamp.get(f"{place}:{digest}") == seen and numpy_importable()
    return None
