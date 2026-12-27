"""A client that leaves during an archive export read leaves no database connection behind.

The statement parks inside SQLite, on the thread of the connection, so the cancel arrives while
the driver call is in flight.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import event

from memtrunk_memory import app as service_app
from memtrunk_memory.admin import archive_export
from tests.service_support import TOKEN
from tests.settings_support import reset_settings_caches
from tests.test_admin_stream_close import _SPECS, _WAIT, _bounded, _Client, _problems
from tests.test_archive_export import _gate, _row, _seed


@pytest_asyncio.fixture
async def export_service(
    db_engine_concurrent: Any, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Any]:
    monkeypatch.setenv("MEMORY_ROLE", "api")
    monkeypatch.setenv("MEMORY_SERVICE_AUTH_TOKEN", TOKEN)
    monkeypatch.setattr(archive_export, "_flight_started", None)
    reset_settings_caches()
    app = service_app.create_app()
    async with app.router.lifespan_context(app):
        _gate(True)
        yield app


@pytest.mark.parametrize("parked_on", ["BEGIN", "SELECT", "ROLLBACK"])
@pytest.mark.parametrize("spec", _SPECS)
async def test_leaving_during_the_export_read_returns_the_database_connection(
    export_service: Any,
    db_engine_concurrent: Any,
    spec: str,
    parked_on: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    await _seed(_row(1))
    loop = asyncio.get_running_loop()
    parked, finish = asyncio.Event(), threading.Event()

    def park(statement: str) -> None:
        if statement.startswith(parked_on) and not parked.is_set():
            loop.call_soon_threadsafe(parked.set)
            finish.wait(_WAIT)

    def trace(connection: Any, *_: Any) -> None:
        connection.run_async(lambda driver: driver.set_trace_callback(park))

    event.listen(db_engine_concurrent.sync_engine, "checkout", trace)
    client = _Client(export_service, spec=spec, post={})
    task = asyncio.create_task(client.run())
    try:
        await _bounded(parked.wait())
        client.gone.set()
        await _bounded(client.left.wait())
    finally:
        finish.set()
    await _bounded(task)

    assert (db_engine_concurrent.pool.checkedout(), _problems(caplog)) == (0, [])
    assert archive_export._flight_started is None
