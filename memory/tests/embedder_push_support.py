"""A fake embedder for the tests of the pushes to its /config endpoint."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass(frozen=True, slots=True)
class Recorded:
    method: str
    url: str
    body: Any
    auth: str | None


@dataclass
class FakeEmbedder:
    """Records each /config request and answers it after *delay* seconds, or after *gate* is set.

    *peak* is the highest number of requests that were in flight at the same time."""

    delay: float = 0.0
    status: int = 200
    gate: asyncio.Event | None = None
    requests: list[Recorded] = field(default_factory=list)
    completed: int = 0
    peak: int = 0
    _active: int = 0

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self._active += 1
        self.peak = max(self.peak, self._active)
        content = request.content
        self.requests.append(
            Recorded(
                request.method,
                str(request.url),
                json.loads(content) if content else None,
                request.headers.get("authorization"),
            )
        )
        try:
            if self.gate is not None:
                await self.gate.wait()
            await asyncio.sleep(self.delay)
        finally:
            self._active -= 1
        self.completed += 1
        return httpx.Response(self.status, json={})

    def bodies(self) -> list[Any]:
        return [recorded.body for recorded in self.requests]


async def wait_until(predicate: Any, *, timeout: float = 5.0) -> None:
    """Poll *predicate* until it holds. Fails the test when it does not hold within *timeout*."""
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)
