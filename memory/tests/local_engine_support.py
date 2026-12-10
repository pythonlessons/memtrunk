"""Doubles for the in-process model of the local engine. No download, no ONNX runtime."""

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path

import pytest

from memtrunk_memory.clients import embedder_client
from memtrunk_memory.clients.embedder_client import FakeEmbedder
from memtrunk_memory.clients.local_embedder import LocalEmbedder
from memtrunk_memory.shared.platform.vector_type import VECTOR_DIM

CONCEPT_WORDS = ("allocator", "arena", "capacity")


class StubLocalModel(LocalEmbedder):
    """A local model whose vectors group the texts that name one idea, with or without a shared
    word. When *gate* is given, every embed call waits for it, so a test controls when the model
    is "ready" with an event and not with a clock."""

    def __init__(self, gate: threading.Event | None = None) -> None:
        super().__init__(Path("/unused"))
        self._gate = gate
        self._fake = FakeEmbedder(VECTOR_DIM)
        self.calls = 0

    @property
    def cached(self) -> bool:
        return True

    def warm(self) -> None:
        self.embed_documents(["warm up"])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self._gate is not None:
            self._gate.wait()
        return self._fake.embed_documents(
            [
                "concept" if any(word in text.lower() for word in CONCEPT_WORDS) else text
                for text in texts
            ]
        )


def use_stub_model(monkeypatch: pytest.MonkeyPatch, model: StubLocalModel) -> None:
    monkeypatch.setattr(embedder_client, "build_local_embedder", lambda *_a, **_k: model)


def fastembed_installed(monkeypatch: pytest.MonkeyPatch, present: bool) -> None:
    """Make ``importlib.util.find_spec("fastembed")`` answer *present*, and import nothing."""
    real = importlib.util.find_spec

    def find_spec(name: str, *args: object) -> object:
        if name == "fastembed":
            return object() if present else None
        return real(name, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
