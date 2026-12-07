"""Shared fixtures — the whole embedder suite runs behind provider=fake so it
never downloads or imports the real fastembed models."""

from __future__ import annotations

import pytest

from embedder_service import models, runtime_overrides
from embedder_service.config import get_settings


@pytest.fixture(autouse=True)
def _fake_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_EMBEDDER_AUTH_TOKEN", "")
    get_settings.cache_clear()
    models.reset_models_for_testing()
    runtime_overrides.reset_overrides()
    yield
    get_settings.cache_clear()
    models.reset_models_for_testing()
    runtime_overrides.reset_overrides()
