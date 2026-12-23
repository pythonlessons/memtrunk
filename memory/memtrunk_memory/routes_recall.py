"""The recall routes of the standalone memory service: ``recall``, ``live-sessions`` and ``hop``."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from .api import (
    HopServiceRequest,
    LiveSessionsServiceRequest,
    RecallServiceRequest,
    execute_service_hop,
    execute_service_live_sessions,
    execute_service_recall,
)
from .request_body import parse_wire


def add_recall_routes(router: APIRouter) -> None:
    """Add the three routes to *router*, which holds the prefix and the auth dependency."""

    @router.post("/recall")
    async def recall(request: Request) -> dict[str, Any]:
        req = await parse_wire(request, RecallServiceRequest.from_wire_dict)
        return (await execute_service_recall(req)).to_wire_dict()

    @router.post("/live-sessions")
    async def live_sessions(request: Request) -> dict[str, Any]:
        req = await parse_wire(request, LiveSessionsServiceRequest.from_wire_dict)
        return (await execute_service_live_sessions(req)).to_wire_dict()

    @router.post("/hop")
    async def hop(request: Request) -> dict[str, Any]:
        req = await parse_wire(request, HopServiceRequest.from_wire_dict)
        return (await execute_service_hop(req)).to_wire_dict()
