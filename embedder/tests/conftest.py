"""Shared fixtures — the whole embedder suite runs behind provider=fake so it
never downloads or imports the real fastembed models."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest

from embedder_service import app as app_module
from embedder_service import models, runtime_overrides
from embedder_service.config import get_settings


@pytest.fixture
def end_loads(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Wait for each load thread of the app, then reset the models.

    A cancelled load ends its task but not its thread. A thread that ends after the reset would
    store its model for the next test."""
    executors: list[ThreadPoolExecutor] = []

    def tracked_executor(max_workers: int) -> ThreadPoolExecutor:
        executors.append(ThreadPoolExecutor(max_workers=max_workers))
        return executors[-1]

    monkeypatch.setattr(app_module, "ThreadPoolExecutor", tracked_executor)

    def end() -> None:
        for executor in executors:
            executor.shutdown(wait=True)
        models.reset_models_for_testing()

    return end


@pytest.fixture(autouse=True)
def _fake_provider(
    monkeypatch: pytest.MonkeyPatch, end_loads: Callable[[], None]
) -> Iterator[None]:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_EMBEDDER_AUTH_TOKEN", "")
    get_settings.cache_clear()
    models.reset_models_for_testing()
    runtime_overrides.reset_overrides()
    yield
    end_loads()
    get_settings.cache_clear()
    runtime_overrides.reset_overrides()
