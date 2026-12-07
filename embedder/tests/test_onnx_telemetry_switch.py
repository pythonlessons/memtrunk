"""The embedder service turns off the usage telemetry of ONNX Runtime before the library loads.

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
    from embedder_service import models

    for build in (models.FastEmbedEmbedder, models.FastEmbedReranker):
        try:
            build()
        except ImportError:
            pass
    """
)


def _switch_at_fastembed_import(tmp_path: Path, **extra: str) -> str:
    stub = tmp_path / "stub"
    (stub / "fastembed").mkdir(parents=True)
    (stub / "fastembed" / "__init__.py").write_text(_STUB_FASTEMBED)
    record = tmp_path / "record.txt"
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path / "home"),
        "PYTHONPATH": str(stub),
        "STUB_RECORD": str(record),
        **extra,
    }
    done = subprocess.run(
        [sys.executable, "-c", _LOAD_THROUGH_STUB],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return record.read_text()


def test_the_switch_is_on_before_fastembed_is_imported(tmp_path: Path) -> None:
    assert _switch_at_fastembed_import(tmp_path) == "1"


def test_an_empty_value_does_not_keep_the_telemetry_on(tmp_path: Path) -> None:
    assert _switch_at_fastembed_import(tmp_path, ORT_DISABLE_TELEMETRY="") == "1"


def test_a_value_that_the_user_set_stays(tmp_path: Path) -> None:
    assert _switch_at_fastembed_import(tmp_path, ORT_DISABLE_TELEMETRY="0") == "0"
