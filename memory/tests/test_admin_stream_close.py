"""The admin stream closes its source and runs ``release`` before the request ends.

The tests drive the application at the ASGI level. The test decides when the client leaves and
what ``send`` does. Each test holds the source generator, so garbage collection cannot close it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Awaitable
from typing import Any
from unittest.mock import AsyncMock

import anyio
import pytest
import pytest_asyncio
from starlette.requests import ClientDisconnect

from memtrunk_memory import app as service_app
from memtrunk_memory.admin import embedder as embedder_admin
from memtrunk_memory.admin.envelope import AdminStream
from memtrunk_memory.closing_stream import ClosingStreamingResponse
from tests.service_support import TOKEN
from tests.settings_support import reset_settings_caches
from tests.test_service_app import _ADMIN

_PATH = "/v1/admin/embedder/logs/stream"
_POST_PATH = "/v1/admin/archive/export"
_WAIT = 10
_DONE = ["closed", "released"]
_SPECS = ["2.3", "2.4"]


class _Client:
    """One request. ``on_start`` and ``on_part`` say what ``send`` does with the response start and
    with a body part: ``keep`` takes it, ``stall`` never returns and ``fail`` raises ``OSError``.
    With ``post``, the request is a ``POST`` of that JSON body. With no ``spec``, the scope has no
    ``asgi`` entry."""

    def __init__(
        self,
        app: Any,
        *,
        on_start: str = "keep",
        on_part: str = "keep",
        spec: str | None = "2.3",
        post: dict[str, Any] | None = None,
    ) -> None:
        self.gone = asyncio.Event()
        self.left = asyncio.Event()
        self.got_start = asyncio.Event()
        self.got_part = asyncio.Event()
        self.sent: list[dict[str, Any]] = []
        self._app = app
        self._on_start = on_start
        self._on_part = on_part
        self._body = b"" if post is None else json.dumps(post).encode()
        self._asked = False
        headers = {
            "authorization": f"Bearer {TOKEN}",
            "x-memory-actor": json.dumps(_ADMIN),
            "x-request-id": "rid-1",
        }
        path = _PATH if post is None else _POST_PATH
        self.scope: dict[str, Any] = {
            "type": "http",
            "http_version": "1.1",
            "method": "GET" if post is None else "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [(name.encode(), value.encode()) for name, value in headers.items()],
            "client": ("test", 1),
            "server": ("memory", 80),
        }
        if spec:
            self.scope["asgi"] = {"version": "3.0", "spec_version": spec}

    async def _receive(self) -> dict[str, Any]:
        if not self._asked:
            self._asked = True
            return {"type": "http.request", "body": self._body, "more_body": False}
        await self.gone.wait()
        self.left.set()
        return {"type": "http.disconnect"}

    async def _send(self, message: dict[str, Any]) -> None:
        self.sent.append(message)
        if message["type"] == "http.response.start":
            self.got_start.set()
            await self._act(self._on_start)
        elif message.get("body"):
            self.got_part.set()
            await self._act(self._on_part)

    async def _act(self, what: str) -> None:
        if what == "fail":
            raise OSError("connection reset")
        if what == "stall":
            await asyncio.Event().wait()

    async def run(self) -> None:
        await self._app(self.scope, self._receive, self._send)


class _Source:
    """A two-part source that records when it closed and when ``release`` ran."""

    def __init__(
        self,
        *,
        waits: bool = False,
        slow_cleanup: bool = False,
        broken_cleanup: bool = False,
        error: Exception | None = None,
    ) -> None:
        self.events: list[str] = []
        self.waiting = asyncio.Event()
        self.chunks = self._chunks(waits, slow_cleanup, broken_cleanup, error)

    async def _chunks(
        self, waits: bool, slow_cleanup: bool, broken_cleanup: bool, error: Exception | None
    ) -> AsyncIterator[bytes]:
        try:
            yield b"one\n"
            if error:
                raise error
            if waits:
                self.waiting.set()
                await asyncio.Event().wait()
            yield b"two\n"
        finally:
            if broken_cleanup:
                raise RuntimeError("cleanup broke")
            if slow_cleanup:
                await asyncio.sleep(0.01)
            self.events.append("closed")

    def release(self) -> None:
        self.events.append("released")


@pytest_asyncio.fixture
async def service(db_engine: Any, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Any]:
    monkeypatch.setenv("MEMORY_ROLE", "api")
    monkeypatch.setenv("MEMORY_SERVICE_AUTH_TOKEN", TOKEN)
    reset_settings_caches()
    app = service_app.create_app()
    async with app.router.lifespan_context(app):
        yield app


def _stream_from(monkeypatch: pytest.MonkeyPatch, chunks: Any, release: Any) -> AsyncMock:
    stream = AdminStream(chunks, "text/plain", {"X-Name": "x"}, (), release)
    monkeypatch.setattr(service_app, "admin_stream", admin_stream := AsyncMock(return_value=stream))
    return admin_stream


def _problems(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


async def _bounded(awaitable: Awaitable[Any]) -> Any:
    return await asyncio.wait_for(awaitable, _WAIT)


async def _serve(client: _Client, events: list[str]) -> list[str]:
    """The events as they are at the moment the application call returns."""
    await client.run()
    return list(events)


async def _leave_after(client: _Client, source: _Source, reached: asyncio.Event) -> list[str]:
    task = asyncio.create_task(_serve(client, source.events))
    await _bounded(reached.wait())
    client.gone.set()
    return await _bounded(task)


@pytest.mark.parametrize("spec", _SPECS)
async def test_leaving_while_the_source_is_paused_closes_it(
    service: Any, spec: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _Source(slow_cleanup=True)
    _stream_from(monkeypatch, source.chunks, source.release)
    client = _Client(service, on_part="stall", spec=spec)

    assert await _leave_after(client, source, client.got_part) == _DONE


@pytest.mark.parametrize("spec", _SPECS)
async def test_leaving_while_the_source_waits_closes_it(
    service: Any, spec: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _Source(waits=True)
    _stream_from(monkeypatch, source.chunks, source.release)

    assert await _leave_after(_Client(service, spec=spec), source, source.waiting) == _DONE


@pytest.mark.parametrize(
    ("on_start", "on_part", "ended"),
    [("keep", "fail", _DONE), ("fail", "keep", ["released"])],
    ids=["a-part", "the-start"],
)
async def test_from_spec_2_4_a_failed_send_ends_the_stream_with_no_error_log(
    service: Any,
    on_start: str,
    on_part: str,
    ended: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = _Source(slow_cleanup=True)
    _stream_from(monkeypatch, source.chunks, source.release)
    client = _Client(service, on_start=on_start, on_part=on_part, spec="2.4")

    assert await _bounded(_serve(client, source.events)) == ended

    assert source.chunks.ag_frame is None and _problems(caplog) == []


@pytest.mark.parametrize("spec", ["2.3", None], ids=["2.3", "no-spec"])
async def test_below_spec_2_4_a_failed_send_stays_an_error(
    service: Any,
    spec: str | None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = _Source(slow_cleanup=True)
    _stream_from(monkeypatch, source.chunks, source.release)

    with pytest.raises(OSError, match="connection reset"):
        await _bounded(_Client(service, on_part="fail", spec=spec).run())

    [problem] = _problems(caplog)
    assert "-> 500" in problem and "connection reset" in problem
    assert source.events == _DONE


@pytest.mark.parametrize(
    "error",
    [OSError("disk read failed"), ClientDisconnect()],
    ids=["os-error", "client-disconnect"],
)
async def test_an_error_of_the_source_propagates_and_is_logged(
    service: Any,
    error: Exception,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = _Source(error=error)
    _stream_from(monkeypatch, source.chunks, source.release)

    with pytest.raises(type(error)) as caught:
        await _bounded(_Client(service, spec="2.4").run())

    assert caught.value is error and source.events == _DONE
    [problem] = _problems(caplog)
    assert "-> 500" in problem


@pytest.mark.parametrize("post", [None, {"user_id": "u1"}], ids=["get", "post"])
@pytest.mark.parametrize("spec", _SPECS)
async def test_a_stream_that_ends_keeps_its_bytes_and_headers(
    service: Any, spec: str, post: dict[str, Any] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _Source(slow_cleanup=True)
    admin_stream = _stream_from(monkeypatch, source.chunks, source.release)
    client = _Client(service, spec=spec, post=post)

    assert await _bounded(_serve(client, source.events)) == _DONE

    assert admin_stream.await_args.kwargs["body"] == post
    assert client.scope["asgi"] == {"version": "3.0", "spec_version": spec}
    start, *parts = client.sent
    assert (start["status"], start["headers"]) == (
        200,
        [
            (b"x-name", b"x"),
            (b"x-memory-audit", b"[]"),
            (b"content-type", b"text/plain; charset=utf-8"),
            (b"x-request-id", b"rid-1"),
        ],
    )
    assert [(part["body"], part["more_body"]) for part in parts] == [
        (b"one\n", True),
        (b"two\n", True),
        (b"", False),
    ]


async def test_leaving_before_the_first_part_releases_the_stream(
    service: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _Source()
    _stream_from(monkeypatch, source.chunks, source.release)
    client = _Client(service, on_start="stall")

    assert await _leave_after(client, source, client.got_start) == ["released"]

    assert not client.got_part.is_set() and source.chunks.ag_frame is None


@pytest.mark.parametrize("spec", _SPECS)
async def test_an_outer_cancel_lets_the_cleanup_finish(
    service: Any, spec: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    source = _Source(slow_cleanup=True)
    _stream_from(monkeypatch, source.chunks, source.release)
    client = _Client(service, on_part="stall", spec=spec)
    scope = anyio.CancelScope()

    async def cancelled_request() -> list[str]:
        with scope:
            await client.run()
        return list(source.events)

    task = asyncio.create_task(cancelled_request())
    await _bounded(client.got_part.wait())
    scope.cancel()

    assert await _bounded(task) == _DONE
    assert _problems(caplog) == []


async def test_a_cleanup_that_fails_still_releases_the_stream(
    service: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _Source(broken_cleanup=True)
    _stream_from(monkeypatch, source.chunks, source.release)
    client = _Client(service, on_part="stall")

    with pytest.raises(RuntimeError, match="cleanup broke"):
        await _leave_after(client, source, client.got_part)

    assert source.events == ["released"]


async def test_a_response_with_no_release_closes_its_source() -> None:
    source = _Source()
    response = ClosingStreamingResponse(source.chunks, None, media_type="text/plain", headers={})

    async def receive() -> dict[str, Any]:
        return await asyncio.get_running_loop().create_future()  # the client says nothing

    async def send(message: dict[str, Any]) -> None:
        if message.get("body"):
            raise OSError("connection reset")

    scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
    await _bounded(response(scope, receive, send))

    assert source.events == ["closed"]


async def test_a_source_without_aclose_is_released(
    service: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Plain:
        def __init__(self) -> None:
            self.parts = [b"one\n"]

        def __aiter__(self) -> Plain:
            return self

        async def __anext__(self) -> bytes:
            if not self.parts:
                raise StopAsyncIteration
            return self.parts.pop()

    events: list[str] = []
    _stream_from(monkeypatch, Plain(), lambda: events.append("released"))
    client = _Client(service)

    assert await _bounded(_serve(client, events)) == ["released"]

    assert b"".join(part["body"] for part in client.sent[1:]) == b"one\n"


@pytest.mark.parametrize("spec", _SPECS)
@pytest.mark.parametrize(
    ("on_part", "answers"),
    [("keep", True), ("stall", True), ("keep", False)],
    ids=["source-waits", "source-paused", "no-answer-yet"],
)
async def test_leaving_closes_the_connection_to_the_embedder(
    service: Any,
    on_part: str,
    answers: bool,
    spec: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    asked, closed = asyncio.Event(), asyncio.Event()
    writers: list[asyncio.StreamWriter] = []

    async def one_frame_then_idle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        writers.append(writer)
        await reader.readuntil(b"\r\n\r\n")
        asked.set()
        if answers:
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: one\n\n")
        with contextlib.suppress(ConnectionError):
            await writer.drain()
            await reader.read()
        closed.set()

    server = await asyncio.start_server(one_frame_then_idle, "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    monkeypatch.setattr(embedder_admin, "effective_embedder_url", lambda: url)
    monkeypatch.setattr(embedder_admin, "effective_embedder_token", lambda: "")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    streams: list[AdminStream] = []
    real_admin_stream = service_app.admin_stream

    async def keep_the_stream(*args: Any, **kwargs: Any) -> AdminStream:
        streams.append(await real_admin_stream(*args, **kwargs))
        return streams[-1]

    monkeypatch.setattr(service_app, "admin_stream", keep_the_stream)
    client = _Client(service, on_part=on_part, spec=spec)
    try:
        task = asyncio.create_task(client.run())
        await _bounded((client.got_part if answers else asked).wait())
        parts = [part["body"] for part in client.sent[1:]]
        assert parts == ([b"data: one\n\n"] if answers else []) and not closed.is_set()
        client.gone.set()
        await _bounded(task)

        await _bounded(closed.wait())
        assert streams[0].chunks.ag_frame is None  # type: ignore[attr-defined]
        assert _problems(caplog) == []
    finally:
        for writer in writers:
            writer.close()
        server.close()
        await _bounded(server.wait_closed())
