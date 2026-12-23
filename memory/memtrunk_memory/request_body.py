"""Decode the JSON body of a request of the standalone memory service."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from fastapi import HTTPException, Request

_T = TypeVar("_T")


async def json_body(request: Request) -> Any:
    try:
        return await request.json()
    except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError are both ValueErrors
        raise HTTPException(status_code=422, detail="request body must be valid JSON") from exc


def decode(from_wire: Callable[[Any], _T], payload: Any) -> _T:
    """Decode *payload* through *from_wire*; a malformed or incomplete one is a 422."""
    try:
        return from_wire(payload)
    except ValueError as exc:  # WireFormatError is a ValueError
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def parse_wire(request: Request, from_wire: Callable[[Any], _T]) -> _T:
    return decode(from_wire, await json_body(request))
