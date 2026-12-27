"""A streaming response that closes its source before the request ends."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import suppress

import anyio
from starlette.responses import StreamingResponse
from starlette.types import Message, Receive, Scope, Send


class _ClientLeft(Exception):
    """``send`` failed because the client left. An error of the source never has this type."""


def _marking_a_leave(send: Send) -> Send:
    async def marked(message: Message) -> None:
        try:
            await send(message)
        except OSError as exc:
            raise _ClientLeft from exc

    return marked


class ClosingStreamingResponse(StreamingResponse):
    """Starlette does not close the body iterator, so a client that leaves early can leave the source
    suspended. This response closes the source and then runs ``release``, however the response ends.

    A source must shield each ``await`` of its own cleanup. A client that leaves while the source
    waits for data cancels the source directly, and the shield here cannot protect that cleanup.
    A source that reads the database must shield its whole session block.

    From ASGI spec 2.4, Starlette does not listen for a disconnect, so a source that waits stays
    open until it has data to send. There, this response gives Starlette a copy of the scope that
    says spec 2.3, so that it listens. A server of spec 2.4 can also raise ``OSError`` from ``send``
    after the client left. The response then ends and raises nothing."""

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
            asgi = scope.get("asgi", {})
            if tuple(map(int, asgi.get("spec_version", "2.0").split("."))) >= (2, 4):
                scope = {**scope, "asgi": {**asgi, "spec_version": "2.3"}}
                send = _marking_a_leave(send)
            with suppress(_ClientLeft):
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
