"""A loopback server that answers a digest call in the Anthropic or the OpenAI-compatible protocol.

It records the path and the credential header of each call, so a test checks the wire protocol.
It never records the request body. The option ``status`` makes it answer each call with one HTTP
error status, with a body that does not hold the credential. The option ``gate`` makes each call
wait for an event, so a test controls when a reply comes and does not use a clock.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

DIGEST = (
    "<digest><title>Biscuit the dog</title>"
    "<summary>The user adopted a dog called Biscuit and plans long walks.</summary>"
    "<decision>Walk Biscuit before breakfast.</decision>"
    '<fact type="preference" confidence="0.9">The user has a dog called Biscuit.</fact>'
    "</digest>"
)
ANTHROPIC_PATH = "/v1/messages"
OPENAI_PATH = "/chat/completions"


@dataclass
class Calls:
    paths: list[str] = field(default_factory=list)
    credentials: list[str] = field(default_factory=list)


def _reply(path: str) -> dict[str, Any]:
    if path == OPENAI_PATH:
        return {
            "choices": [
                {"message": {"role": "assistant", "content": DIGEST}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 30},
        }
    return {
        "type": "message",
        "role": "assistant",
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": DIGEST}],
        "usage": {"input_tokens": 12, "output_tokens": 30},
    }


@contextmanager
def summarizer_stub(
    *, status: int = 200, gate: threading.Event | None = None
) -> Iterator[tuple[str, Calls]]:
    """Serve on a free loopback port. Yields the base URL and the record of the calls."""
    calls = Calls()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - the http.server hook name
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            calls.paths.append(self.path)
            calls.credentials.append(
                self.headers.get("x-api-key") or self.headers.get("Authorization") or ""
            )
            if gate is not None:
                gate.wait(timeout=30)
            body = json.dumps(
                _reply(self.path) if status == 200 else {"error": {"message": "stub refusal"}}
            ).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", calls
    finally:
        server.shutdown()
        server.server_close()
