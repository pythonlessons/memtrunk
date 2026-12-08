"""A loopback model server that runs as its own process, for the DolphinBench rehearsal.

Start it with ``python dolphinbench_rehearsal_server.py --port-file FILE --log FILE``. It binds a
free port on 127.0.0.1 and writes the port number into the port file once it listens. Each
``POST /v1/messages`` writes one JSON line into the log before the reply, so a test can count the
requests that arrived. The log never holds a header, so a key never reaches it.

The reply is a fixed text with usage that has cache fields. With ``--delay`` the server waits
before it answers, so a test has a window to kill a run. With ``--tool-every N`` every Nth request
that holds no tool result asks for the first offered tool from ``--tool`` that exists in the
request. SIGTERM stops the server.
"""

from __future__ import annotations

import argparse
import json
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

USAGE = {
    "input_tokens": 100,
    "output_tokens": 20,
    "cache_read_input_tokens": 10,
    "cache_creation_input_tokens": 5,
}


def _has_tool_result(messages: list[dict[str, Any]]) -> bool:
    return any(
        isinstance(m.get("content"), list)
        and any(b.get("type") == "tool_result" for b in m["content"])
        for m in messages
    )


def _tool_names(body: dict[str, Any]) -> list[str]:
    return [tool["name"] for tool in body.get("tools", [])]


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.count = 0
        self.lock = threading.Lock()
        self.log = Path(args.log).open("a", encoding="utf-8")
        super().__init__(("127.0.0.1", 0), Handler)

    def next_request(self, entry: dict[str, Any]) -> int:
        with self.lock:
            self.count += 1
            self.log.write(json.dumps({"n": self.count, **entry}) + "\n")
            self.log.flush()
            return self.count

    def reply_for(self, number: int, body: dict[str, Any]) -> dict[str, Any]:
        args, names = self.args, _tool_names(body)
        pick = next((name for name in args.tool if name in names), None)
        if (
            pick is not None
            and args.tool_every
            and number % args.tool_every == 0
            and not _has_tool_result(body["messages"])
        ):
            block = {"type": "tool_use", "id": f"toolu_{number}", "name": pick, "input": {}}
            return {"content": [block], "stop_reason": "tool_use"}
        text = f"Noted, request {number}."
        return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_message(self, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        entry = {
            "t": round(time.time(), 3),
            "model": body.get("model"),
            "tools": _tool_names(body),
            "tool_result": _has_tool_result(body["messages"]),
            "chars": len(json.dumps(body)),
        }
        number = self.server.next_request(entry)
        time.sleep(self.server.args.delay)
        reply = {
            "id": f"msg_{number}",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "usage": USAGE,
            **self.server.reply_for(number, body),
        }
        raw = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port-file", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--tool-every", type=int, default=0)
    parser.add_argument("--tool", action="append", default=[])
    server = Server(parser.parse_args())
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    Path(server.args.port_file).write_text(str(server.server_port), encoding="utf-8")
    server.serve_forever()
    server.server_close()


if __name__ == "__main__":
    main()
