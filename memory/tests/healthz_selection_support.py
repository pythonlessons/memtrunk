"""The fixture and helpers that both ``selection`` block test files of ``GET /healthz`` use.

``stand_in_places`` is autouse. It runs in each test module that imports it.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory.shared import extensions, selection_health
from memtrunk_memory.shared import selection_artifact as art
from tests.settings_support import reset_settings_caches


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


def _hold_seat(monkeypatch: pytest.MonkeyPatch, provider: Any = None) -> None:
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    held = [] if provider is None else [extensions.MemoryExtension(selection=provider)]
    monkeypatch.setattr(extensions, "_registered", held)


async def _block(client: Any) -> dict[str, Any]:
    return (await client.get("/healthz")).json()["selection"]
