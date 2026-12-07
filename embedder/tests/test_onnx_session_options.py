"""Regression tests proving the ONNX-Runtime CPU memory arena stays disabled on
every fastembed session `_onnx_kwargs()` constructs (the embedder and both
reranker cascade tiers) — the fix for the unbounded-RSS-under-load OOM (the
ORT CPU BFC arena extends across inferences and never releases; see
`_onnx_kwargs()`'s docstring in `models.py` for the full rationale).

Two independent layers:
  - Layer 1, a pure unit test of `_onnx_kwargs()` itself — always runs, never
    imports fastembed. Proves the flag we control is actually set.
  - Layer 2, a subprocess tripwire against the real fastembed package —
    guards against a future fastembed release silently dropping
    `enable_cpu_mem_arena` from its exposed-session-options seam (unknown
    kwargs are swallowed by fastembed's `**kwargs` with no error, so a
    regression there would otherwise pass silently and reopen the OOM). Runs
    in a subprocess so importing the real fastembed package here can never
    poison `test_suite_never_imports_the_real_fastembed_dependency` in
    test_models.py, and skips (with a stated reason) when fastembed isn't
    installed in this interpreter.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import textwrap

import pytest

from embedder_service import models


class TestOnnxKwargsDisablesCpuMemArena:
    def test_enable_cpu_mem_arena_is_false(self) -> None:
        assert models._onnx_kwargs()["enable_cpu_mem_arena"] is False


_FASTEMBED_AVAILABLE = importlib.util.find_spec("fastembed") is not None

_EXPOSED_SESSION_OPTIONS_PROBE = textwrap.dedent(
    """\
    from fastembed.common.onnx_model import OnnxModel

    assert "enable_cpu_mem_arena" in OnnxModel.EXPOSED_SESSION_OPTIONS
    print("OK")
    """
)


@pytest.mark.skipif(
    not _FASTEMBED_AVAILABLE,
    reason=(
        "fastembed not installed in this interpreter (this backend venv installs "
        "embedder --no-deps) — runs wherever real fastembed is present"
    ),
)
def test_enable_cpu_mem_arena_stays_an_exposed_fastembed_session_option() -> None:
    """Tripwire for a future fastembed release that stops threading
    `enable_cpu_mem_arena` through to `onnxruntime.SessionOptions`: our kwarg
    would then be silently swallowed by fastembed's `**kwargs`, quietly
    re-enabling the arena and reopening the OOM with no test failure anywhere
    else. Subprocess-isolated so the real fastembed import never lands in
    this process's `sys.modules`."""
    result = subprocess.run(
        [sys.executable, "-c", _EXPOSED_SESSION_OPTIONS_PROBE],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"stderr={result.stderr}\nstdout={result.stdout}"
    assert "OK" in result.stdout
