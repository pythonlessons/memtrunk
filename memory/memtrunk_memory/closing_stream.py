"""A streaming response that closes its source before the request ends."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping

import anyio
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send


class ClosingStreamingResponse(StreamingResponse):
    """Starlette does not close the body iterator, so a client that leaves early can leave the source
    suspended. This response closes the source and then runs ``release``, however the response ends.

    A source must shield each ``await`` of its own cleanup. Below ASGI spec 2.4, a client that leaves
    while the source waits for data cancels the source directly, and the shield here cannot protect
    that cleanup. From spec 2.4, nothing cancels the wait, so the source stays open until it sends."""

    def __init__(
        self,
        source: AsyncIterator[bytes],
        release: Callable[[], None] | None,
        *,
        media_type: str,
        headers: Mapping[str, str],
    ) -> None:
        super().__init__(source, media_type=media_type, headers=headers)
        self._release = release

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # The shield lets the cleanup of the source await while the request is cancelled.
            with anyio.CancelScope(shield=True):
                try:
                    if aclose := getattr(self.body_iterator, "aclose", None):
                        await aclose()
                finally:
                    if self._release is not None:
                        self._release()
