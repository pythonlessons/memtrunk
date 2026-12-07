"""A running standalone service over ASGI, for the tests of ``memtrunk_memory.app``.

The service's lifespan runs against the suite's in-memory SQLite engine (the ``db_engine``
fixture), exactly as it runs against PostgreSQL in production, minus the advisory lock and the
LISTEN connection that need a live server.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack

import httpx
import pytest
import pytest_asyncio

from memtrunk_memory.app import create_app
from tests.settings_support import reset_settings_caches

TOKEN = "gateway-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}

ServiceFactory = Callable[..., Awaitable[httpx.AsyncClient]]


@pytest_asyncio.fixture
async def make_service(db_engine, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[ServiceFactory]:
    """``await make_service(role="api", MEMORY_SERVICE_AUTH_TOKEN=...)`` -> a client of a started
    service. Torn down (lifespan shutdown included) before the database fixture goes."""
    stack = AsyncExitStack()

    async def make(role: str = "api", **env: str) -> httpx.AsyncClient:
        monkeypatch.setenv("MEMORY_ROLE", role)
        monkeypatch.setenv("MEMORY_SERVICE_AUTH_TOKEN", TOKEN)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        reset_settings_caches()
        app = create_app()
        await stack.enter_async_context(app.router.lifespan_context(app))
        return await stack.enter_async_context(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://memory")
        )

    yield make
    await stack.aclose()
