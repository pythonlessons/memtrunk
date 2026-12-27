"""A retrieval run with the recall gate on, end to end through ``run.sh``.

A smoke run drops the gate options, so this test starts a run that is not a smoke run. The runner,
the recall path, the local embedder class and the gate provider are the real ones. The fakes live in
a temp folder, and only the processes of the run see them:

* a ``fastembed`` package that gives one of two vectors, by one word of the text,
* empty model files, with the stamp that says that their hashes were checked,
* a gate artifact that scores the cosine of a row and the question only, and its registry pin,
* a ``sha256sum`` that accepts the small dataset. ``run.sh`` takes the pinned public file only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_memory.clients.local_embedder import (  # noqa: E402
    _STAMP_NAME,
    LOCAL_MODEL_FILES,
    _snapshot_dir,
)
from tests import locomo_benchmark_support as support  # noqa: E402
from tests.selection_stub import (  # noqa: E402
    DIM,
    build_stub,
    canonical_bytes,
    install_model_cache,
    stub_pin,
)

support.require_folder()

FOLDER = support.REPOSITORY / "benchmarks" / "longmemeval"
MARKER = "kayak"
SESSIONS = {
    "marked-1": "I stored the red kayak in the shed behind the house.",
    "marked-2": "The kayak paddle hangs on the wall of the garage.",
    "plain-1": "I stored the winter tires in the cellar.",
    "plain-2": "The garden hose hangs on a hook by the back door.",
}
MARKED = sorted(name for name, text in SESSIONS.items() if MARKER in text)
ENTRY = {
    "question_id": "gate",
    "question_type": "single-session-user",
    "question": "Where did I store the kayak?",
    "answer": "in the shed",
    "haystack_session_ids": list(SESSIONS),
    "haystack_dates": ["2023/05/20 (Sat) 02:21"] * len(SESSIONS),
    "haystack_sessions": [[{"role": "user", "content": text}] for text in SESSIONS.values()],
    "answer_session_ids": ["marked-1"],
}

FAKE_FASTEMBED = f"""\
import numpy as np


class TextEmbedding:
    list_supported_models = staticmethod(list)
    add_custom_model = staticmethod(lambda **_: None)

    def __init__(self, *_, **__):
        pass

    def embed(self, texts, **_):
        for text in texts:
            vector = np.zeros({DIM})
            vector[0 if {MARKER!r} in text.lower() else 1] = 1.0
            yield vector
"""
FAKE_DESCRIPTION = 'PoolingType = {"MEAN": "MEAN"}\nModelSource = dict\n'


def gate_artifact() -> dict[str, Any]:
    """A gate that keeps a row when its vector points where the question vector points.

    The adapter matrix is zero and the second head has no weight, so the probability is
    ``sigmoid(8 * cosine - 4)``: 0.98 for the same vector and 0.02 for another one."""
    stub = build_stub(threshold=0.5)
    stub["adapter"] = {"w": [0.0] * (DIM * DIM), "a": 8.0, "b": -4.0, "plattA": 1.0, "plattB": 0.0}
    stub["head"] |= {"alpha": 1.0, "beta": 0.0, "bias": 0.0, "calA": 1.0, "calB": 0.0}
    stub["head"]["calBlend"] = 0.0
    return stub


def install_model(cache: Path) -> tuple[str, int]:
    """Put the empty model files and the gate artifact into *cache*.

    Return the hash and the size of the artifact."""
    snapshot = _snapshot_dir(install_model_cache(cache))
    stamp = {
        rel: [
            pin["sha256"],
            (info := (snapshot / rel).stat()).st_size,
            info.st_mtime_ns,
            info.st_ino,
        ]
        for rel, pin in LOCAL_MODEL_FILES.items()
    }
    (cache / _STAMP_NAME).write_text(json.dumps(stamp), encoding="utf-8")
    artifact = gate_artifact()
    digest, size = stub_pin(artifact)
    (cache / "selection").mkdir()
    (cache / "selection" / f"{digest}.json").write_bytes(canonical_bytes(artifact))
    # The embedder refuses a cache that another user can enter and write, whatever the umask is.
    cache.chmod(0o700)
    return digest, size


def install_stubs(folder: Path, digest: str, size: int) -> None:
    """Write the modules and the tool that the processes of the run find before the real ones."""
    pinned = (FOLDER / "scripts" / "longmemeval_s.sha256").read_text(encoding="utf-8").split()[0]
    files = {
        "fastembed/__init__.py": FAKE_FASTEMBED,
        "fastembed/common/__init__.py": "",
        "fastembed/common/model_description.py": FAKE_DESCRIPTION,
        "sitecustomize.py": "from memtrunk_memory.shared import selection_artifact\n"
        f"selection_artifact.SELECTION_ARTIFACTS = {{{digest!r}: {size}}}\n",
        "bin/sha256sum": f'#!/bin/sh\necho "{pinned}  $1"\n',
    }
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
    (folder / "bin" / "sha256sum").chmod(0o755)


def run_environment(root: Path, dataset: Path) -> dict[str, str]:
    """The environment of ``run.sh``, without the memory variables and model cache of this host."""
    stubs = root / "stubs"
    base = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("MEMORY_", "MEMTRUNK_", "HF_"))
    }
    return base | {
        "HOME": str(root / "home"),
        "PATH": f"{stubs / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": str(stubs),
        "HF_HUB_OFFLINE": "1",
        "MEMORY_LOCAL_EMBEDDER_CACHE_DIR": str(root / "models"),
        "MEMTRUNK_MEMORY_EXTENSIONS": "off",
        "MEMTRUNK_PYTHON": sys.executable,
        "MEMTRUNK_LONGMEMEVAL_BYTES": str(dataset.stat().st_size),
        "MEMTRUNK_LONGMEMEVAL_URL": (root / "no-download").as_uri(),
        "MEMTRUNK_LONGMEMEVAL_POLL": "0.1",
    }


def run_preset(preset: str, root: Path, env: dict[str, str]) -> dict[str, Any]:
    """Run one preset of the LongMemEval folder. Return its manifest and its two rows."""
    result = subprocess.run(
        [
            "bash", str(FOLDER / "run.sh"), "--preset", preset, "--allow-dirty",
            "--data-dir", str(root / "data"),
            "--runs-dir", str(root / preset / "runs"),
            "--results-dir", str(root / preset / "results"),
        ],
        cwd=root, env=env, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    [run_dir] = (root / preset / "runs").iterdir()
    rows = {
        name: json.loads((run_dir / f"{name}.jsonl").read_text(encoding="utf-8"))
        for name in ("retrieval", "recall")
    }
    return rows | {"manifest": json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))}


def test_the_gate_changes_a_row_of_a_retrieval_run(tmp_path: Path) -> None:
    # This case can take more than 5 seconds. It runs run.sh twice, with the gate on and off, and
    # each run starts several Python processes and builds its own store. The two runs share no
    # store, so they run at the same time.
    dataset = tmp_path / "data" / "longmemeval_s_cleaned.json"
    dataset.parent.mkdir()
    dataset.write_text(json.dumps([ENTRY]), encoding="utf-8")
    digest, size = install_model(tmp_path / "models")
    install_stubs(tmp_path / "stubs", digest, size)
    env = run_environment(tmp_path, dataset)
    with ThreadPoolExecutor(max_workers=2) as pool:
        on, off = pool.map(
            lambda preset: run_preset(preset, tmp_path, env),
            ("retrieval-gate-on", "retrieval-gate-off"),
        )

    settings = dict(on["manifest"]["settings"])
    assert settings["smoke"] is False
    assert settings.pop("selection") == {"mode": "on", "artifactSha256": digest}
    assert settings.pop("packerMode") == "density"
    assert off["manifest"]["settings"] == settings | {"selection": {"mode": "off"}}
    assert on["manifest"]["memory"] == off["manifest"]["memory"]
    assert on["manifest"]["memory"]["embedding_provider"] == "local"

    # Without the gate every session comes back, so the gate has rows to drop.
    assert sorted(off["retrieval"]["ranked"]) == sorted(SESSIONS)
    assert sorted(on["retrieval"]["ranked"]) == MARKED
    assert off["recall"]["selectionApplied"] is None
    assert on["recall"]["selectionApplied"] is True
    # The packer delivered every row that the gate kept, so the gate alone removed the others.
    assert on["recall"]["deliveredCount"] == on["recall"]["keptCount"]
    assert on["recall"]["denseSkipped"] is off["recall"]["denseSkipped"] is False
