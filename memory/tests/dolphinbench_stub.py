"""A scripted local server for the Anthropic messages route, for the DolphinBench loop tests.

It binds a free port on 127.0.0.1. Each ``POST /v1/messages`` takes the next step of the script. A
step is a ``Reply`` (a finished reply with usage), a ``Failure`` (an HTTP error status, with an
optional ``Retry-After``), a ``Hang`` (the server reads the request and then never answers, so
the client times out after the request was sent) or ``Garbled`` (a 200 reply that the client
cannot decode). The server logs every request, so a test can show what the request held and that
no request arrived.

Like Haiku 5.5, the server answers HTTP 400 to a request with ``temperature``, ``top_p`` or
``top_k``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SAMPLING_FIELDS = ("temperature", "top_p", "top_k")
DEFAULT_USAGE = {
    "input_tokens": 100,
    "output_tokens": 20,
    "cache_read_input_tokens": 0,
    "cache_creation_input_tokens": 0,
}


@dataclass(frozen=True)
class Reply:
    content: list[dict[str, Any]]
    stop_reason: str = "end_turn"
    usage: Mapping[str, Any] = field(default_factory=lambda: dict(DEFAULT_USAGE))


@dataclass(frozen=True)
class Failure:
    status: int
    retry_after: str | None = None
    message: str = "stub failure"
    echo_key: bool = False


@dataclass(frozen=True)
class Hang:
    pass


@dataclass(frozen=True)
class Garbled:
    """An HTTP 200 reply that claims gzip content encoding and carries a body that is not gzip."""


Step = Reply | Failure | Hang | Garbled


@dataclass(frozen=True)
class Request:
    path: str
    headers: dict[str, str]
    body: dict[str, Any]


def text_reply(
    text: str, usage: Mapping[str, Any] | None = None, stop_reason: str = "end_turn"
) -> Reply:
    return Reply(
        [{"type": "text", "text": text}],
        stop_reason,
        dict(DEFAULT_USAGE if usage is None else usage),
    )


def tool_reply(
    uses: Sequence[tuple[str, str, Any]], text: str = "", usage: Mapping[str, Any] | None = None
) -> Reply:
    """A reply that asks for tools. Each use is ``(id, name, input)``."""
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    blocks += [{"type": "tool_use", "id": i, "name": n, "input": data} for i, n, data in uses]
    return Reply(blocks, "tool_use", dict(DEFAULT_USAGE if usage is None else usage))


class MessagesStub:
    def __init__(self, script: Sequence[Step], *, hang_seconds: float = 5.0) -> None:
        self.requests: list[Request] = []
        self._script = list(script)
        self._hang_seconds = hang_seconds
        self._lock = threading.Lock()
        self._release = threading.Event()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_port}"

    def __enter__(self) -> MessagesStub:
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                headers = {name.lower(): value for name, value in self.headers.items()}
                status, reply, extra = stub.answer(self.path, headers, body)
                if status is None:
                    stub._release.wait(stub._hang_seconds)
                    self.close_connection = True
                    return
                raw = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for name, value in extra.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(raw)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._release.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def answer(
        self, path: str, headers: dict[str, str], body: dict[str, Any]
    ) -> tuple[int | None, dict[str, Any] | bytes, dict[str, str]]:
        with self._lock:
            self.requests.append(Request(path, headers, body))
            step = self._script.pop(0) if self._script else Failure(599, message="script is empty")
        if path != "/v1/messages" or "anthropic-version" not in headers:
            return 404, _error("not_found", "no route"), {}
        if field_name := next((name for name in SAMPLING_FIELDS if name in body), None):
            return 400, _error("invalid_request_error", f"`{field_name}` is deprecated"), {}
        if isinstance(step, Garbled):
            return 200, b"this is not gzip data", {"Content-Encoding": "gzip"}
        if isinstance(step, Hang):
            return None, {}, {}
        if isinstance(step, Failure):
            message = (
                f"{step.message} (key {headers.get('x-api-key', '')})"
                if step.echo_key
                else step.message
            )
            extra = {"Retry-After": step.retry_after} if step.retry_after is not None else {}
            return step.status, _error("api_error", message), extra
        return (
            200,
            {
                "id": "msg_stub",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": step.content,
                "stop_reason": step.stop_reason,
                "usage": dict(step.usage),
            },
            {},
        )


def _error(kind: str, message: str) -> dict[str, Any]:
    return {"type": "error", "error": {"type": kind, "message": message}}
