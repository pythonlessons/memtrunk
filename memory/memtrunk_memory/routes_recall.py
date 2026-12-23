"""The recall routes of the standalone memory service: ``recall``, ``live-sessions`` and ``hop``."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, Final, TypeVar

from fastapi import APIRouter, HTTPException, Request

from .api import (
    HopServiceRequest,
    LiveSessionsServiceRequest,
    RecallServiceRequest,
    execute_service_hop,
    execute_service_live_sessions,
    execute_service_recall,
)
from .request_body import parse_wire
from .shared import recall_limits

# The status of a request that its client closed. Nobody reads the reply.
CLIENT_CLOSED_REQUEST: Final = 499

_T = TypeVar("_T")


async def _client_gone(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def _unless_disconnected(request: Request, work: Coroutine[Any, Any, _T]) -> _T:
    """Await *work*. With ``memoryRecallStopOnDisconnect`` on, cancel it when the client closes the
    connection. Read the request body first, because this takes the next messages of the request.

    *work* runs as one task, so it reads the context variables that it sets."""
    if not recall_limits.recall_stop_on_disconnect():
        return await work
    job = asyncio.create_task(work)
    watcher = asyncio.create_task(_client_gone(request))
    try:
        done, _ = await asyncio.wait((job, watcher), return_when=asyncio.FIRST_COMPLETED)
        if job not in done:
            watcher.result()  # a failed watcher raises here, it is not a disconnect
    finally:
        job.cancel()
        watcher.cancel()
        await asyncio.wait((job, watcher))
        if not job.cancelled():
            # Marks the error as read. Else asyncio logs its text when the task is collected.
            job.exception()
    if job not in done:
        raise HTTPException(status_code=CLIENT_CLOSED_REQUEST, detail="client closed the request")
    return job.result()


def add_recall_routes(router: APIRouter) -> None:
    """Add the three routes to *router*, which holds the prefix and the auth dependency."""

    @router.post("/recall")
    async def recall(request: Request) -> dict[str, Any]:
        req = await parse_wire(request, RecallServiceRequest.from_wire_dict)
        return (await _unless_disconnected(request, execute_service_recall(req))).to_wire_dict()

    @router.post("/live-sessions")
    async def live_sessions(request: Request) -> dict[str, Any]:
        req = await parse_wire(request, LiveSessionsServiceRequest.from_wire_dict)
        return (await execute_service_live_sessions(req)).to_wire_dict()

    @router.post("/hop")
    async def hop(request: Request) -> dict[str, Any]:
        req = await parse_wire(request, HopServiceRequest.from_wire_dict)
        return (await _unless_disconnected(request, execute_service_hop(req))).to_wire_dict()
