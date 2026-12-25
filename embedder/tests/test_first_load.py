"""The first model load: startup ends only after it, so the service accepts no request before.

The outage alert of the memory service depends on this fact. A long first load gives its health
probe no answer."""

from __future__ import annotations

import asyncio
import threading

import pytest

from embedder_service import app as app_module
from embedder_service import models
from embedder_service.config import get_settings

_GIVE_UP_SEC = 30.0
_EARLY_SEC = 0.2


async def test_startup_accepts_no_request_before_the_first_load_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = threading.Event(), threading.Event()
    serving, stop = asyncio.Event(), asyncio.Event()

    def build() -> models.FakeEmbedder:
        entered.set()
        if not release.wait(_GIVE_UP_SEC):
            raise RuntimeError("the test did not release the build")
        return models.FakeEmbedder(get_settings().memory_embedding_dim)

    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "onnx")
    get_settings.cache_clear()
    monkeypatch.setattr(models, "FastEmbedEmbedder", build)
    app = app_module.create_app()

    async def serve() -> None:
        async with app.router.lifespan_context(app):
            serving.set()
            await stop.wait()

    server = asyncio.create_task(serve())
    try:
        assert await asyncio.to_thread(entered.wait, _GIVE_UP_SEC)
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(_EARLY_SEC):
                await serving.wait()
        release.set()
        async with asyncio.timeout(_GIVE_UP_SEC):
            await serving.wait()
        assert models.embedder_load_state() == "loaded"
    finally:
        release.set()
        stop.set()
        async with asyncio.timeout(_GIVE_UP_SEC):
            await server
