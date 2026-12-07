"""A seeded stand-in for the selection artifact, built at test time from dyadic numbers.

Every value is a small multiple of a power of two, so a float32 holds it exactly and the JSON round
trip is exact. The stub has the format 1 field set. It is never written into the package, and its
hash is never in the real registry.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory.clients.local_embedder import LOCAL_MODEL_FILES, _snapshot_dir

needs_numpy = pytest.mark.skipif(
    importlib.util.find_spec("numpy") is None, reason="numpy is not installed"
)


def install_model_cache(cache: Path) -> Path:
    """Write empty files for every pinned model file, so the model counts as cached.

    The files hold no model. ``model_cached`` only checks that they exist.
    """
    snapshot = _snapshot_dir(cache)
    for rel in LOCAL_MODEL_FILES:
        (snapshot / rel).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / rel).touch()
    return cache


STUB_SEED = 7
STUB_THRESHOLD = 0.375
DIM = 384
WIDTH = 108
HIDDEN_1 = 64
HIDDEN_2 = 32
KNOTS = 64


def _vector(rng: random.Random, count: int, span: int, step: int) -> list[float]:
    return [rng.randint(-span, span) / step for _ in range(count)]


def _matrix(rng: random.Random, rows: int, cols: int, span: int, step: int) -> list[list[float]]:
    return [_vector(rng, cols, span, step) for _ in range(rows)]


def build_stub(seed: int = STUB_SEED, *, threshold: float = STUB_THRESHOLD) -> dict[str, Any]:
    rng = random.Random(seed)
    return {
        "format": 1,
        "threshold": threshold,
        "adapter": {
            "w": _vector(rng, DIM * DIM, 64, 1024),
            "a": 4.0,
            "b": -0.5,
            "plattA": 1.0,
            "plattB": 0.0,
        },
        "head": {
            "mean": _vector(rng, WIDTH, 8, 8),
            "den": [1.0 + rng.randint(0, 16) / 8 for _ in range(WIDTH)],
            "W1u": _matrix(rng, WIDTH, HIDDEN_1, 16, 64),
            "W1v": _matrix(rng, WIDTH, HIDDEN_1, 16, 64),
            "b1u": _vector(rng, HIDDEN_1, 8, 64),
            "b1v": _vector(rng, HIDDEN_1, 8, 64),
            "W2u": _matrix(rng, HIDDEN_1, HIDDEN_2, 16, 64),
            "W2v": _matrix(rng, HIDDEN_1, HIDDEN_2, 16, 64),
            "b2u": _vector(rng, HIDDEN_2, 8, 64),
            "b2v": _vector(rng, HIDDEN_2, 8, 64),
            "wOut": _vector(rng, HIDDEN_2, 16, 32),
            "bOut": 0.25,
            "alpha": 1.0,
            "beta": 0.5,
            "bias": -0.25,
            "calA": 1.0,
            "calB": 0.0,
            "calBlend": 0.5,
            "calX": [k / KNOTS for k in range(KNOTS)],
            "calY": sorted(rng.randint(0, KNOTS) / KNOTS for _ in range(KNOTS)),
        },
    }


def canonical_bytes(artifact: dict[str, Any]) -> bytes:
    return json.dumps(artifact, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def stub_pin(artifact: dict[str, Any]) -> tuple[str, int]:
    """The hash and size that a registry would hold for this artifact."""
    data = canonical_bytes(artifact)
    return hashlib.sha256(data).hexdigest(), len(data)


def write_stub(folder: Path, seed: int = STUB_SEED) -> tuple[Path, str, int]:
    """Write one stub into ``folder`` as ``<sha256>.json``. Return its path, hash and size."""
    stub = build_stub(seed)
    digest, size = stub_pin(stub)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{digest}.json"
    path.write_bytes(canonical_bytes(stub))
    return path, digest, size
