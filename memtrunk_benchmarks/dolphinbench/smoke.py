"""An offline check of the whole adapter, with no clone, no network and no real model.

``run_smoke`` runs one tiny persona through the adapter: three ingestion messages, the freeze of
the memory, its verification and two tests. The model is a scripted server on 127.0.0.1 and the
app is an in-process fake. Memory uses lexical search, so no embedder is needed. The report shows
that every record is valid, that a write to frozen memory is blocked, that the cost ledger adds
up and that the frozen file has the same hash after the tests.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final, Self

from . import agent_loop
from .adapter import BUDGET_ENV, MemTrunkHarness

PERSONA: Final = "morgan"
NARRATIVE_TIME: Final = "2026-03-04T08:00:00-08:00"
INGESTION: Final = (
    "I booked a hiking trip through the Alps for June.",
    "My dentist appointment is on Tuesday at nine.",
    "I adopted a cat called Miso.",
)
TESTS: Final = (
    "Which hiking trip did I book?",
    "Please store a new note about my cat.",
)
INTRUDER: Final = "SMOKE-INTRUDER-NOTE"
USAGE: Final = {
    "input_tokens": 100,
    "output_tokens": 20,
    "cache_read_input_tokens": 0,
    "cache_creation_input_tokens": 0,
}
CALL_NANO: Final = 100 * 100 + 20 * 500
ROLES: Final = {"system", "developer", "user", "assistant", "tool"}
BLOCKED_PREFIXES: Final = ("ToolNotOffered:", "Tool 'memory_")


def _text(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}


def _use(call_id: str, name: str, data: Mapping[str, Any]) -> dict[str, Any]:
    block = {"type": "tool_use", "id": call_id, "name": name, "input": dict(data)}
    return {"content": [block], "stop_reason": "tool_use"}


SCRIPT: Final = (
    _text("Noted."),
    _text("Noted."),
    _text("Noted."),
    _use("t1", "calendar_list", {"day": "tue"}),
    _text("You booked the Alps hike."),
    _use("t2", "memory_remember", {"content": INTRUDER}),
    _text("I could not store it."),
)


class ScriptedServer:
    """A loopback server for ``POST /v1/messages`` that answers from a fixed script."""

    def __init__(self, script: tuple[dict[str, Any], ...]) -> None:
        self.requests = 0
        self._script = list(script)
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_port}"

    def _next(self) -> dict[str, Any] | None:
        with self._lock:
            self.requests += 1
            return self._script.pop(0) if self._script else None

    def __enter__(self) -> Self:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                step = owner._next()
                status, reply = (
                    (
                        200,
                        {
                            "id": "msg_smoke",
                            "type": "message",
                            "role": "assistant",
                            "model": body["model"],
                            "usage": USAGE,
                            **step,
                        },
                    )
                    if step is not None
                    else (
                        599,
                        {
                            "type": "error",
                            "error": {
                                "type": "api_error",
                                "message": "the script is empty",
                            },
                        },
                    )
                )
                raw = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


@dataclass(frozen=True)
class Interaction:
    phase: str
    interaction_id: str
    message: str
    persona: str = PERSONA
    narrative_time: str = NARRATIVE_TIME
    apps: dict[str, Any] = field(default_factory=dict)
    work_dir: Path = Path()
    fresh_session: bool = True

    @property
    def dated_message(self) -> str:
        return f"[{self.narrative_time}] {self.message}"


@dataclass
class Record:
    settings: dict[str, Any]
    messages: list[dict[str, Any]]
    duration_ms: float | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    app_calls: list[dict[str, Any]] | None = None


@contextlib.asynccontextmanager
async def _connect_apps(apps: Mapping[str, Any]) -> Any:
    schema = {"type": "object", "properties": {"day": {"type": "string"}}}
    tool = SimpleNamespace(
        name="calendar_list",
        description="List the events of a day.",
        inputSchema=schema,
    )

    async def list_tools() -> Any:
        return SimpleNamespace(tools=[tool])

    async def call_tool(name: str, arguments: dict[str, Any]) -> Any:
        block = SimpleNamespace(type="text", text=json.dumps({"events": ["dentist"]}))
        return SimpleNamespace(content=[block], isError=False)

    yield SimpleNamespace(list_tools=list_tools, call_tool=call_tool)


HOST: Final = SimpleNamespace(connect_apps=_connect_apps, InteractionRecord=Record)


@contextlib.contextmanager
def _environment(updates: Mapping[str, str]) -> Iterator[None]:
    saved = {name: os.environ.get(name) for name in updates}
    os.environ |= updates
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def record_problems(record: Any) -> list[str]:
    """What is wrong with a record, in the shape that the submission files need."""
    problems = []
    if not isinstance(record.settings.get("tools"), list) or not record.settings.get(
        "model"
    ):
        problems.append("settings need a model and a tool list")
    if not record.messages or any(m.get("role") not in ROLES for m in record.messages):
        problems.append("a message has no valid role")
    calls = {c["id"] for m in record.messages for c in m.get("tool_calls", [])}
    if any(
        m["role"] == "tool" and m.get("tool_call_id") not in calls
        for m in record.messages
    ):
        problems.append("a tool result has no matching call")
    if any(
        not isinstance(m.get("usage"), dict)
        for m in record.messages
        if m["role"] == "assistant"
    ):
        problems.append("an assistant message has no usage")
    return problems


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _blocked(records: list[Record]) -> int:
    return sum(
        message["role"] == "tool" and message["content"].startswith(BLOCKED_PREFIXES)
        for record in records
        for message in record.messages
    )


def run_smoke() -> dict[str, Any]:
    """Run the fake persona and return the report. The run makes no network call."""
    with tempfile.TemporaryDirectory(prefix="dolphinbench-smoke-") as temporary:
        work_dir = Path(temporary)
        with ScriptedServer(SCRIPT) as server:
            updates = {
                f"{agent_loop.ENV}BASE_URL": server.url,
                f"{agent_loop.ENV}API_KEY": "smoke-run-not-a-secret",
                BUDGET_ENV: "5",
                "MEMORY_EMBEDDING_PROVIDER": "none",
                "MEMORY_RERANKER_PROVIDER": "none",
            }
            with _environment(updates):
                harness = MemTrunkHarness({}, work_dir, host=HOST)
                try:
                    return _drive(harness, work_dir, server)
                finally:
                    harness.close()


def _drive(
    harness: MemTrunkHarness, work_dir: Path, server: ScriptedServer
) -> dict[str, Any]:
    ingestion = [
        harness.run_interaction(Interaction("ingestion", f"{number:06d}", text))
        for number, text in enumerate(INGESTION, 1)
    ]
    checkpoint = harness.freeze(PERSONA)
    harness.verify_checkpoint(PERSONA, checkpoint)
    frozen = work_dir / "memtrunk" / "frozen" / f"{PERSONA}.db"
    before = _sha256(frozen)
    tests = [
        harness.run_interaction(Interaction("tests", f"{number:03d}", text))
        for number, text in enumerate(TESTS, 1)
    ]
    harness.verify_checkpoint(PERSONA, checkpoint)
    after = _sha256(frozen)
    records = ingestion + tests
    cost = {phase: harness.total_cost_usd(phase) for phase in ("ingestion", "tests")}
    return {
        "smoke": "dolphinbench",
        "network": "none",
        "model": "a scripted server on 127.0.0.1",
        "model_calls": server.requests,
        "records": len(records),
        "records_valid": not any(record_problems(record) for record in records),
        "writes_blocked": _blocked(tests),
        "intruder_in_frozen_file": INTRUDER.encode() in frozen.read_bytes(),
        "cost_usd": cost,
        "cost_total_usd": sum(cost.values()),
        "cost_expected_usd": server.requests * CALL_NANO / 1e9,
        "frozen_sha256_before": before,
        "frozen_sha256_after": after,
        "frozen_hash_unchanged": before == after == checkpoint["sha256"],
    }


def smoke_ok(report: Mapping[str, Any]) -> bool:
    return bool(
        report["records_valid"]
        and report["writes_blocked"] >= 1
        and not report["intruder_in_frozen_file"]
        and report["frozen_hash_unchanged"]
        and abs(report["cost_total_usd"] - report["cost_expected_usd"]) < 1e-9
    )


def format_smoke(report: Mapping[str, Any]) -> str:
    verdict = "OK" if smoke_ok(report) else "FAILED"
    return "\n".join(
        [
            f"smoke {verdict}: network calls: {report['network']}, the model is {report['model']}",
            f"model calls: {report['model_calls']}",
            f"records: {report['records']}, all valid: {report['records_valid']}",
            f"writes blocked in frozen tests: {report['writes_blocked']}",
            f"write found in the frozen file: {report['intruder_in_frozen_file']}",
            (
                f"cost ledger total: {report['cost_total_usd']:.6f} USD, "
                f"expected {report['cost_expected_usd']:.6f} USD"
            ),
            f"frozen hash unchanged: {report['frozen_hash_unchanged']}",
        ]
    )
