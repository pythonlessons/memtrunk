"""The local embedder turns off the usage telemetry of ONNX Runtime before the library loads.

ONNX Runtime reads the switch ``ORT_DISABLE_TELEMETRY`` when it is imported. Each test runs a new
interpreter, so no earlier import can hide a wrong order. A stub ``fastembed`` on the module path
records the value of the switch at the moment of its own import, which is the moment that the real
package would import ``onnxruntime``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from memtrunk_memory.clients import local_embedder

_SWITCH = "ORT_DISABLE_TELEMETRY"

_STUB_FASTEMBED = textwrap.dedent(
    """
    import os
    from pathlib import Path

    Path(os.environ["STUB_RECORD"]).write_text(os.environ.get("ORT_DISABLE_TELEMETRY", "<unset>"))
    raise ImportError("stub")
    """
)

_LOAD_THROUGH_STUB = textwrap.dedent(
    """
    import sys
    from pathlib import Path

    from memtrunk_memory.clients import local_embedder

    try:
        local_embedder._load_model(Path(sys.argv[1]), 0)
    except ImportError:
        pass
    """
)

_IMPORT_ONLY = textwrap.dedent(
    """
    import os
    import sys

    import memtrunk_memory.clients.local_embedder

    print(os.environ.get("ORT_DISABLE_TELEMETRY", "<unset>"), "onnxruntime" in sys.modules)
    """
)

_EMBED_ONE = textwrap.dedent(
    """
    import os
    from pathlib import Path

    from memtrunk_memory.clients.local_embedder import LocalEmbedder

    print(len(LocalEmbedder(Path(os.environ["MEMORY_LOCAL_EMBEDDER_CACHE_DIR"])).embed_query("hi")))
    """
)


def _env(home: Path, **extra: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "MEMTRUNK_MEMORY_EXTENSIONS": "off",
        **extra,
    }


def _run(code: str, env: dict[str, str], *args: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", code, *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _switch_at_fastembed_import(tmp_path: Path, **extra: str) -> str:
    home = tmp_path / "home"
    stub = tmp_path / "stub"
    (stub / "fastembed").mkdir(parents=True)
    (stub / "fastembed" / "__init__.py").write_text(_STUB_FASTEMBED)
    record = tmp_path / "record.txt"
    env = _env(home, PYTHONPATH=str(stub), STUB_RECORD=str(record), **extra)
    _run(_LOAD_THROUGH_STUB, env, str(tmp_path / "cache"))
    return record.read_text()


def test_the_switch_is_on_when_the_module_is_imported(tmp_path: Path) -> None:
    assert _run(_IMPORT_ONLY, _env(tmp_path)) == "1 False"


def test_the_switch_is_on_before_fastembed_is_imported(tmp_path: Path) -> None:
    assert _switch_at_fastembed_import(tmp_path) == "1"


def test_a_value_that_the_user_set_stays(tmp_path: Path) -> None:
    assert _switch_at_fastembed_import(tmp_path, **{_SWITCH: "0"}) == "0"
    assert _run(_IMPORT_ONLY, _env(tmp_path, **{_SWITCH: "0"})) == "0 False"


def test_an_empty_value_does_not_keep_the_telemetry_on(tmp_path: Path) -> None:
    assert _switch_at_fastembed_import(tmp_path, **{_SWITCH: ""}) == "1"
    assert _run(_IMPORT_ONLY, _env(tmp_path, **{_SWITCH: ""})) == "1 False"


def _cached_model_dir() -> Path | None:
    configured = os.environ.get("MEMORY_LOCAL_EMBEDDER_CACHE_DIR")
    if configured and local_embedder.model_cached(path := Path(configured)):
        return path
    return None


@pytest.mark.skipif(_cached_model_dir() is None, reason="needs a model cache without a download")
def test_a_real_embed_leaves_no_telemetry_files_in_the_home(tmp_path: Path) -> None:
    cache = _cached_model_dir()
    assert cache is not None
    home = tmp_path / "home"
    home.mkdir()
    env = _env(home, MEMORY_LOCAL_EMBEDDER_CACHE_DIR=str(cache), HF_HUB_OFFLINE="1")
    assert _run(_EMBED_ONE, env) == "384"
    leftovers = [p for p in home.rglob("*") if "Microsoft" in p.parts or ".onnxruntime" in p.parts]
    assert leftovers == []
