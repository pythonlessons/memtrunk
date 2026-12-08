"""The DolphinBench harness adapter: the five runner methods on memory, the model loop and the ledger.

``memtrunk_benchmarks`` lives beside ``memory/`` in the repository root; a ``memory/`` lifted out on
its own skips this file. No test reaches a real endpoint. The model loop talks to a scripted stub
on 127.0.0.1 and the app tools are a fake MCP connection. The two tests that need a DolphinBench
clone skip when ``DOLPHINBENCH_ROOT`` is unset.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import functools
import gc
import importlib
import json
import logging
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from tests.settings_support import reset_settings_caches

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

import memtrunk_benchmarks  # noqa: E402
from memtrunk_benchmarks import _qa_llm  # noqa: E402
from memtrunk_benchmarks.dolphinbench import adapter, agent_loop, ledger  # noqa: E402
from memtrunk_benchmarks.dolphinbench import memory as dolphin_memory  # noqa: E402
from memtrunk_benchmarks.dolphinbench.adapter import (  # noqa: E402
    InteractionAborted,
    MemTrunkHarness,
)
from memtrunk_benchmarks.dolphinbench.agent_loop import RequestRejected  # noqa: E402
from memtrunk_benchmarks.dolphinbench.ledger import BudgetExceeded, UnknownModel  # noqa: E402
from memtrunk_benchmarks.dolphinbench.memory import (  # noqa: E402
    FrozenMemoryChanged,
    MemoryHarness,
)
from tests.dolphinbench_stub import (  # noqa: E402
    Failure,
    MessagesStub,
    Step,
    text_reply,
    tool_reply,
)

KEY = "sk-ant-MARKER-4c81d09e7a3b52f6"
PERSONA = "morgan"
HIKING = "I booked a hiking trip through the Alps for June"
ASK = "Which hiking trip did I book in the Alps?"
ADAPTER_FILE = Path(memtrunk_benchmarks.__path__[0]) / "dolphinbench" / "adapter.py"
REPO_ROOT = Path(memtrunk_benchmarks.__path__[0]).parent
CALL_NANO = 100 * 100 + 20 * 500


@dataclass(frozen=True)
class Interaction:
    persona: str
    phase: Literal["ingestion", "tests"]
    interaction_id: str
    message: str
    narrative_time: str
    apps: dict
    work_dir: Path
    fresh_session: bool = True

    @property
    def dated_message(self) -> str:
        return f"[{self.narrative_time}] {self.message}"


@dataclass
class InteractionRecord:
    settings: dict
    messages: list[dict]
    duration_ms: float | None = None
    attempts: list[dict] = field(default_factory=list)
    app_calls: list[dict] | None = None


def request(
    phase: Literal["ingestion", "tests"],
    interaction_id: str,
    message: str,
    *,
    persona: str = PERSONA,
) -> Interaction:
    apps = {"command": "unused", "args": [], "env": {}}
    return Interaction(
        persona, phase, interaction_id, message, "2026-03-04T08:00:00-08:00", apps, Path()
    )


class FakeApp:
    """A stand-in for the MCP connection of the DolphinBench apps."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], int]] = []
        self.connections = 0
        self.closed = 0
        self.replies: list[Any] = []
        self.host = SimpleNamespace(connect_apps=self.connect, InteractionRecord=InteractionRecord)

    @contextlib.asynccontextmanager
    async def connect(self, apps: dict[str, Any]) -> Any:
        self.connections += 1
        tool = SimpleNamespace(
            name="calendar_list",
            description="List the events of a day.",
            inputSchema={"type": "object", "properties": {"day": {"type": "string"}}},
        )

        async def list_tools() -> Any:
            return SimpleNamespace(tools=[tool])

        async def call_tool(name: str, arguments: dict[str, Any]) -> Any:
            self.calls.append((name, arguments, threading.get_ident()))
            if self.replies:
                if isinstance(reply := self.replies.pop(0), BaseException):
                    raise reply
                return reply
            block = SimpleNamespace(type="text", text=json.dumps({"events": ["dentist"]}))
            return SimpleNamespace(content=[block], isError=False)

        try:
            yield SimpleNamespace(list_tools=list_tools, call_tool=call_tool)
        finally:
            self.closed += 1


@dataclass
class Rig:
    harness: MemTrunkHarness
    stub: MessagesStub
    app: FakeApp
    work_dir: Path

    def another(self) -> MemTrunkHarness:
        return MemTrunkHarness({}, self.work_dir, host=self.app.host)

    def store(self, persona: str = PERSONA) -> Path:
        return self.work_dir / "memtrunk" / "stores" / persona / "benchmark.db"

    def frozen(self, persona: str = PERSONA) -> Path:
        return self.work_dir / "memtrunk" / "frozen" / f"{persona}.db"

    def system_blocks(self, index: int) -> list[str]:
        return [block["text"] for block in self.stub.requests[index].body["system"]]


@pytest.fixture
def build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Callable[..., Rig]:
    stack = ExitStack()
    request.addfinalizer(stack.close)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    reset_settings_caches()

    def make(
        script: list[Step],
        *,
        options: dict[str, Any] | None = None,
        budget: str = "5",
        directory: str = "run",
    ) -> Rig:
        stub = stack.enter_context(MessagesStub(script))
        monkeypatch.setenv("MEMTRUNK_DOLPHINBENCH_BASE_URL", stub.url)
        monkeypatch.setenv("MEMTRUNK_DOLPHINBENCH_API_KEY", KEY)
        monkeypatch.setenv("MEMTRUNK_DOLPHINBENCH_BUDGET_USD", budget)
        app, work_dir = FakeApp(), tmp_path / directory
        harness = MemTrunkHarness(options or {}, work_dir, host=app.host)
        stack.callback(harness.close)
        return Rig(harness, stub, app, work_dir)

    return make


def count(database: Path, table: str) -> int:
    with contextlib.closing(sqlite3.connect(database)) as connection:
        return connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def contents(database: Path) -> list[str]:
    with contextlib.closing(sqlite3.connect(database)) as connection:
        return [row[0] for row in connection.execute("SELECT content FROM memory_capture_turn")]


def roles(record: InteractionRecord) -> list[str]:
    return [message["role"] for message in record.messages]


def test_ingestion_records_the_dated_message_once_and_keeps_the_turn(
    build: Callable[..., Rig],
) -> None:
    rig = build([text_reply("Noted, the Alps trip."), text_reply("The Alps trip in June.")])
    first_request = request("ingestion", "000001", HIKING)
    first = rig.harness.run_interaction(first_request)
    assert roles(first) == ["system", "user", "assistant"]
    assert [m["content"] for m in first.messages if m["role"] == "user"] == [
        first_request.dated_message
    ]
    assert first.messages[-1]["usage"] == {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }
    assert {k: v for k, v in first.settings.items() if k != "tools"} == {
        "model": "claude-haiku-5-5",
        "max_tokens": 4096,
    }
    assert first.app_calls is None
    assert first.duration_ms is not None
    assert [(a["turn"], a["attempt"], a["status"], a["basis"]) for a in first.attempts] == [
        (1, 1, 200, "usage")
    ]
    assert json.loads(json.dumps(first.attempts)) == first.attempts
    assert len(rig.system_blocks(0)) == 1
    assert contents(rig.store()) == [first_request.dated_message, "Noted, the Alps trip."]

    second = rig.harness.run_interaction(request("ingestion", "000002", ASK))
    blocks = rig.system_blocks(1)
    assert len(blocks) == 2
    assert "Alps" in blocks[1]
    assert [m["content"] for m in second.messages if m["role"] == "system"] == blocks
    assert count(rig.store(), "memory_capture_turn") == 4


def test_a_repeated_interaction_id_adds_no_row(build: Callable[..., Rig]) -> None:
    rig = build([text_reply("Noted."), text_reply("Noted again.")])
    same = request("ingestion", "000001", HIKING)
    rig.harness.run_interaction(same)
    before = count(rig.store(), "memory_capture_turn"), count(rig.store(), "session_memory")
    rig.harness.run_interaction(same)
    after = count(rig.store(), "memory_capture_turn"), count(rig.store(), "session_memory")
    assert after == before
    assert len(rig.stub.requests) == 2


def test_hooks_mode_queues_the_session_and_raw_mode_stores_the_verbatim_turn(
    build: Callable[..., Rig],
) -> None:
    hooks = build([text_reply("Noted.")])
    hooks.harness.run_interaction(request("ingestion", "000001", HIKING))
    assert count(hooks.store(), "consolidation_job") == 1
    hooks.harness.close()

    script = [text_reply("Noted."), text_reply("Alps it is.")]
    raw = build(script, options={"memory_mode": "raw"}, directory="raw")
    raw.harness.run_interaction(request("ingestion", "000001", HIKING))
    assert count(raw.store(), "memory_capture_turn") == 0
    assert count(raw.store(), "consolidation_job") == 0
    raw.harness.run_interaction(request("ingestion", "000002", ASK))
    blocks = raw.system_blocks(1)
    assert len(blocks) == 2
    assert "Alps" in blocks[1]


def test_a_test_runs_on_frozen_memory_with_every_write_blocked(build: Callable[..., Rig]) -> None:
    uses = [
        ("t1", "memory_remember", {"content": "INTRUDER"}),
        ("t2", "calendar_list", {"day": "mon"}),
    ]
    rig = build([text_reply("Noted."), tool_reply(uses), text_reply("Done.")])
    rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    checkpoint = rig.harness.freeze(PERSONA)
    frozen_bytes = rig.frozen().read_bytes()
    captured = count(rig.frozen(), "memory_capture_turn")

    caller = threading.get_ident()
    record = rig.harness.run_interaction(request("tests", "001", ASK))

    tool_messages = [m for m in record.messages if m["role"] == "tool"]
    assert tool_messages[0]["content"].startswith("ToolNotOffered:")
    assert "memory_remember" in tool_messages[0]["content"]
    assert json.loads(tool_messages[1]["content"]) == {"events": ["dentist"]}
    assert rig.app.calls == [("calendar_list", {"day": "mon"}, caller)]
    assert (rig.app.connections, rig.app.closed) == (2, 2)

    system = [m["content"] for m in record.messages if m["role"] == "system"]
    assert len(system) == 2
    assert "Alps" in system[1]
    offered = {tool["name"] for tool in rig.stub.requests[-1].body["tools"]}
    assert offered == {"calendar_list", "memory_recall", "memory_entities", "memory_graph"}

    assert rig.frozen().read_bytes() == frozen_bytes
    rig.harness.verify_checkpoint(PERSONA, checkpoint)
    assert count(rig.frozen(), "memory_capture_turn") == captured
    assert b"INTRUDER" not in frozen_bytes
    assert count(rig.store(), "memory_capture_turn") == captured


def test_every_memory_call_runs_on_one_thread_that_has_no_event_loop(
    build: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, int, bool]] = []

    def spy(name: str) -> None:
        original = getattr(MemoryHarness, name)

        @functools.wraps(original)
        def wrapper(self: MemoryHarness, *args: Any, **kwargs: Any) -> Any:
            try:
                asyncio.get_running_loop()
                running = True
            except RuntimeError:
                running = False
            seen.append((name, threading.get_ident(), running))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(MemoryHarness, name, wrapper)

    for name in (
        "recall",
        "capture_turn",
        "queue_consolidation",
        "freeze",
        "verify",
        "frozen_view",
    ):
        spy(name)
    uses = [("t1", "calendar_list", {"day": "mon"})]
    rig = build([text_reply("Noted."), tool_reply(uses), text_reply("Done.")])
    rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    checkpoint = rig.harness.freeze(PERSONA)
    rig.harness.verify_checkpoint(PERSONA, checkpoint)
    rig.harness.run_interaction(request("tests", "001", ASK))

    assert [name for name, _, _ in seen] == [
        "recall",
        "capture_turn",
        "queue_consolidation",
        "freeze",
        "verify",
        "frozen_view",
    ]
    assert len({ident for _, ident, _ in seen}) == 1
    assert threading.get_ident() not in {ident for _, ident, _ in seen}
    assert not any(running for _, _, running in seen)
    assert [ident for _, _, ident in rig.app.calls] == [threading.get_ident()]


def test_the_worker_runs_jobs_in_order_passes_errors_and_restarts() -> None:
    worker = adapter._Worker()
    main = threading.get_ident()
    first, second = worker.call(threading.get_ident), worker.call(threading.get_ident)
    assert first == second != main
    with pytest.raises(ZeroDivisionError):
        worker.call(lambda: 1 / 0)
    worker.stop()
    worker.stop()
    assert worker.call(lambda: "again") == "again"
    worker.stop()


def test_freeze_then_verify_works_in_a_second_object_and_a_tampered_copy_fails(
    build: Callable[..., Rig], tmp_path: Path
) -> None:
    rig = build([text_reply("Noted.")])
    rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    checkpoint = rig.harness.freeze(PERSONA)
    rig.harness.close()

    again = rig.another()
    again.verify_checkpoint(PERSONA, checkpoint)
    again.close()

    copy = tmp_path / "copy"
    shutil.copytree(rig.work_dir, copy)
    target = copy / "memtrunk" / "frozen" / f"{PERSONA}.db"
    target.chmod(0o644)
    data = bytearray(target.read_bytes())
    data[-1] ^= 0x01
    target.write_bytes(bytes(data))
    tampered = MemTrunkHarness({}, copy, host=rig.app.host)
    with pytest.raises(FrozenMemoryChanged):
        tampered.verify_checkpoint(PERSONA, checkpoint)
    tampered.close()


def test_total_cost_equals_the_ledger_sums_per_phase_and_needs_no_environment(
    build: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = build([text_reply("One."), text_reply("Two."), text_reply("Three.")])
    rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    rig.harness.run_interaction(request("ingestion", "000002", ASK))
    rig.harness.freeze(PERSONA)
    rig.harness.run_interaction(request("tests", "001", ASK))
    rows = ledger.read_rows(rig.work_dir / "ledger.jsonl")
    by_phase = {
        phase: sum(row["cost_nano"] for row in rows if row["phase"] == phase) / ledger.NANO
        for phase in ("ingestion", "tests")
    }
    assert by_phase == {"ingestion": 2 * CALL_NANO / ledger.NANO, "tests": CALL_NANO / ledger.NANO}
    assert rig.harness.total_cost_usd("ingestion") == by_phase["ingestion"]
    assert rig.harness.total_cost_usd("tests") == by_phase["tests"]
    rig.harness.close()

    for name in ("BASE_URL", "API_KEY", "BUDGET_USD"):
        monkeypatch.delenv(f"MEMTRUNK_DOLPHINBENCH_{name}")
    fresh = rig.another()
    assert fresh.total_cost_usd("ingestion") == by_phase["ingestion"]
    assert fresh.total_cost_usd("tests") == by_phase["tests"]
    with pytest.raises(ValueError, match="phase"):
        fresh.total_cost_usd("grading")
    empty = MemTrunkHarness({}, rig.work_dir.parent / "empty")
    assert empty.total_cost_usd("ingestion") == 0.0


def test_identity_is_stable_and_holds_no_secret_path_url_or_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    environments = [
        ("sk-ant-first-secret", "http://127.0.0.1:1111", "3.5"),
        (KEY, "https://api.example.invalid:8443", "77"),
    ]
    identities = []
    for secret, url, budget in environments:
        monkeypatch.setenv("MEMTRUNK_DOLPHINBENCH_API_KEY", secret)
        monkeypatch.setenv("MEMTRUNK_DOLPHINBENCH_BASE_URL", url)
        monkeypatch.setenv("MEMTRUNK_DOLPHINBENCH_BUDGET_USD", budget)
        identities.append(MemTrunkHarness({}, tmp_path / "run").identity())
    assert identities[0] == identities[1]
    identity = identities[0]
    assert json.loads(json.dumps(identity)) == identity
    text = json.dumps(identity)
    for forbidden in (*(v for env in environments for v in env), str(tmp_path), "127.0.0.1"):
        assert forbidden not in text
    assert identity["reference"] == "MemTrunk with claude-haiku-5-5, direct Messages API harness"
    assert identity["arm"] == "memtrunk"
    assert identity["thinking"] == "disabled"
    assert identity["embedding_provider"] == "none"
    assert identity["reranker_provider"] == "none"
    assert identity["price_nano_usd_per_token"]["output"] == 500
    assert identity["memory_processing_cost_usd"] == 0.0
    assert identity["memtrunk_memory_version"]
    other = MemTrunkHarness({"memory_mode": "raw", "max_turns": 5}, tmp_path / "run").identity()
    assert other != identity
    assert (other["memory_mode"], other["max_turns"]) == ("raw", 5)


@pytest.mark.parametrize("budget", [None, "", "abc", "0", "-1", "nan", "inf"])
def test_a_missing_or_invalid_budget_raises_before_any_request(
    build: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch, budget: str | None
) -> None:
    rig = build([text_reply("never sent")])
    if budget is None:
        monkeypatch.delenv("MEMTRUNK_DOLPHINBENCH_BUDGET_USD")
    else:
        monkeypatch.setenv("MEMTRUNK_DOLPHINBENCH_BUDGET_USD", budget)
    with pytest.raises(_qa_llm.ConfigError, match="MEMTRUNK_DOLPHINBENCH_BUDGET_USD"):
        rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    assert rig.stub.requests == []
    assert rig.app.connections == 0
    assert not (rig.work_dir / "ledger.jsonl").exists()


@pytest.mark.parametrize("name", ["API_KEY", "BASE_URL"])
def test_a_missing_endpoint_setting_raises_before_any_request(
    build: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    rig = build([text_reply("never sent")])
    monkeypatch.delenv(f"MEMTRUNK_DOLPHINBENCH_{name}")
    with pytest.raises(_qa_llm.ConfigError, match=name):
        rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    assert rig.stub.requests == []


def test_a_small_budget_raises_budget_exceeded_before_the_request(
    build: Callable[..., Rig],
) -> None:
    rig = build([text_reply("never sent")], budget="0.0001")
    with pytest.raises(BudgetExceeded) as caught:
        rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    assert caught.value.partial is not None
    assert rig.stub.requests == []
    assert rig.harness.total_cost_usd("ingestion") == 0.0
    assert rig.app.closed == rig.app.connections == 1
    assert count(rig.store(), "memory_capture_turn") == 0


def test_a_loop_error_passes_through_and_writes_nothing_to_memory(
    build: Callable[..., Rig],
) -> None:
    rig = build([Failure(400, message="bad request")])
    with pytest.raises(RequestRejected) as caught:
        rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    assert caught.value.status == 400
    assert caught.value.partial is not None
    assert (rig.app.connections, rig.app.closed) == (1, 1)
    assert len(rig.stub.requests) == 1
    assert count(rig.store(), "memory_capture_turn") == 0
    assert count(rig.store(), "consolidation_job") == 0


def test_the_constructor_and_identity_touch_no_network_database_or_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("BASE_URL", "API_KEY", "BUDGET_USD"):
        monkeypatch.delenv(f"MEMTRUNK_DOLPHINBENCH_{name}", raising=False)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the constructor touched the network, a database or a resource")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(sqlite3, "connect", forbidden)
    for name in ("MemoryHarness", "Ledger", "AgentLoop"):
        monkeypatch.setattr(adapter, name, forbidden)
    work_dir = tmp_path / "never-created"
    harness = MemTrunkHarness({"model": "claude-haiku-5-5"}, work_dir)
    harness.identity()
    assert not work_dir.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"budget_usd": 5}, "unknown options: budget_usd"),
        ({"ceiling": 1, "api_key": "x"}, "unknown options: api_key, ceiling"),
        ({"arm": "control"}, "control arm is not implemented yet"),
        ({"arm": "other"}, "control arm is not implemented yet"),
        ({"memory_mode": "full"}, "memory_mode must be one of: hooks, raw"),
        ({"model": ""}, "model must be a non-empty string"),
        ({"max_tokens": 0}, "max_tokens must be a positive integer"),
        ({"max_tokens": True}, "max_tokens must be a positive integer"),
        ({"max_turns": "12"}, "max_turns must be a positive integer"),
    ],
)
def test_a_bad_option_is_rejected_with_a_clear_message(
    tmp_path: Path, options: dict[str, Any], message: str
) -> None:
    with pytest.raises(_qa_llm.ConfigError, match=message):
        MemTrunkHarness(options, tmp_path)


def test_an_unknown_model_is_rejected_and_none_means_no_options(tmp_path: Path) -> None:
    with pytest.raises(UnknownModel):
        MemTrunkHarness({"model": "claude-unpriced"}, tmp_path)
    assert (
        MemTrunkHarness(None, tmp_path).identity()["max_tokens"]
        == agent_loop.LoopConfig("", "").max_tokens
    )


def test_an_unknown_phase_is_rejected(build: Callable[..., Rig]) -> None:
    rig = build([text_reply("never sent")])
    with pytest.raises(ValueError, match="phase"):
        rig.harness.run_interaction(request("grading", "001", ASK))  # type: ignore[arg-type]
    assert rig.stub.requests == []


def test_the_key_appears_in_no_record_ledger_identity_log_or_file(
    build: Callable[..., Rig], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    rig = build([text_reply("Noted."), Failure(400, message="refused", echo_key=True)])
    record = rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    with pytest.raises(RequestRejected) as caught:
        rig.harness.run_interaction(request("ingestion", "000002", ASK))
    rig.harness.freeze(PERSONA)
    rig.harness.close()
    texts = [
        json.dumps(record.__dict__),
        json.dumps(rig.harness.identity()),
        json.dumps(caught.value.partial.messages),
        str(caught.value),
        caplog.text,
    ]
    assert not any(KEY in text for text in texts)
    for path in rig.work_dir.rglob("*"):
        if path.is_file():
            assert KEY.encode() not in path.read_bytes(), path


def test_the_adapter_imports_only_allowed_modules_and_loads_the_host_by_name() -> None:
    tree = ast.parse(ADAPTER_FILE.read_text(encoding="utf-8"))
    allowed = set(sys.stdlib_module_names) | {"httpx", "memtrunk_benchmarks", "memtrunk_memory"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            assert node.level <= 2, "a relative import leaves memtrunk_benchmarks"
            continue
        imported = (
            [a.name for a in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
            if isinstance(node, ast.ImportFrom)
            else []
        )
        for name in imported:
            assert name.split(".")[0] in allowed, name
            if name.startswith("memtrunk_memory"):
                assert name == "memtrunk_memory.hooks_cli", name
    loaded = {
        id(argument)
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "importlib.import_module"
        for argument in call.args
    }
    named = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.split(".")[0] in {"harness", "examples"}
    ]
    assert {node.value for node in named} == {"examples.mcp_connection", "harness.adapter"}
    assert all(id(node) in loaded for node in named)


def test_the_recorded_settings_hold_the_tools_the_model_saw_in_both_phases(
    build: Callable[..., Rig],
) -> None:
    uses = [("t1", "calendar_list", {"day": "mon"})]
    rig = build([text_reply("Noted."), tool_reply(uses), text_reply("Done.")])
    ingested = rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    rig.harness.freeze(PERSONA)
    tested = rig.harness.run_interaction(request("tests", "001", ASK))
    sent = [r.body["tools"] for r in rig.stub.requests]

    assert ingested.settings["tools"] == sent[0]
    assert [tool["name"] for tool in ingested.settings["tools"]] == ["calendar_list"]
    assert tested.settings["tools"] == sent[1] == sent[2]
    names = [tool["name"] for tool in tested.settings["tools"]]
    assert names[0] == "calendar_list"
    assert set(names[1:]) == {"memory_recall", "memory_entities", "memory_graph"}
    assert set(tested.settings["tools"][0]) == {"name", "description", "input_schema"}
    for record in (ingested, tested):
        assert {k: v for k, v in record.settings.items() if k != "tools"} == {
            "model": "claude-haiku-5-5",
            "max_tokens": 4096,
        }
        assert json.loads(json.dumps(record.settings)) == record.settings


def test_a_full_tool_snapshot_on_every_ingestion_record_fits_the_package_file_limit() -> None:
    schema = {
        "type": "object",
        "properties": {
            name: {"type": kind, "description": f"The {name} of the request."}
            for name, kind in (("query", "string"), ("limit", "integer"), ("day", "string"))
        },
        "required": ["query"],
    }
    tools = [
        {
            "name": f"app_tool_{index:02d}",
            "description": "Describe what the tool does and what it returns. " * 5,
            "input_schema": schema,
        }
        for index in range(39)
    ]
    bare = agent_loop.ConversationResult(
        settings={"model": "claude-haiku-5-5", "max_tokens": 4096},
        messages=[],
        attempts=[],
        duration_ms=0.0,
        turns=0,
    )
    settings = adapter._with_tools(bare, tools).settings
    size = len(json.dumps(settings, separators=(",", ":")).encode())
    assert 10_000 < size < 40_000
    assert size * 11_147 < 512 * 1024 * 1024


def app_result(*blocks: tuple[str, str], error: bool = False) -> Any:
    content = [SimpleNamespace(type=kind, text=text) for kind, text in blocks]
    return SimpleNamespace(content=content, isError=error)


@pytest.mark.parametrize(
    ("reply", "shown", "flagged"),
    [
        (
            app_result(("text", "calendar offline"), error=True),
            "AppToolError: calendar offline",
            True,
        ),
        (app_result(("text", "a"), ("image", "")), "a\n[image content omitted]", False),
        (app_result(("image", "")), "[image content omitted]", False),
        (app_result(), "[empty result]", False),
        (app_result(error=True), "AppToolError: the app tool failed without a message", True),
    ],
)
def test_an_app_result_reaches_the_model_with_its_error_and_every_block(
    build: Callable[..., Rig], reply: Any, shown: str, flagged: bool
) -> None:
    rig = build([tool_reply([("t1", "calendar_list", {})]), text_reply("Done.")])
    rig.app.replies.append(reply)
    record = rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    assert [m["content"] for m in record.messages if m["role"] == "tool"] == [shown]
    result = rig.stub.requests[1].body["messages"][-1]["content"][0]
    assert result["content"] == shown
    assert result.get("is_error", False) is flagged


def test_a_tool_that_was_not_offered_is_refused_and_never_reaches_the_app(
    build: Callable[..., Rig],
) -> None:
    uses = [("t1", "send_email", {"to": "x"}), ("t2", "memory_recall", {"query": "x"})]
    rig = build([tool_reply(uses), text_reply("Done.")])
    record = rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    contents = [m["content"] for m in record.messages if m["role"] == "tool"]
    assert [c.split(":")[0] for c in contents] == ["ToolNotOffered", "ToolNotOffered"]
    assert rig.app.calls == []
    flags = [b.get("is_error") for b in rig.stub.requests[1].body["messages"][-1]["content"]]
    assert flags == [True, True]


def test_the_model_cannot_override_the_project_of_a_memory_call(
    build: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []
    original = dolphin_memory.FrozenView.call

    def spy(self: Any, name: str, arguments: Any) -> str:
        seen.append((name, dict(arguments)))
        return original(self, name, arguments)

    monkeypatch.setattr(dolphin_memory.FrozenView, "call", spy)
    uses = [("t1", "memory_recall", {"query": "Alps", "project": "/somewhere/else"})]
    rig = build([text_reply("Noted."), tool_reply(uses), text_reply("Done.")])
    rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    rig.harness.freeze(PERSONA)
    rig.harness.run_interaction(request("tests", "001", ASK))
    assert seen == [("memory_recall", {"query": "Alps", "project": dolphin_memory.PROJECT})]


@pytest.mark.parametrize("mode", ["hooks", "raw"])
def test_an_aborted_interaction_stops_at_its_next_tool_call_and_writes_no_memory(
    build: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    writes: list[str] = []
    for name in ("capture_turn", "queue_consolidation", "remember"):
        monkeypatch.setattr(MemoryHarness, name, lambda *a, _n=name, **k: writes.append(_n))
    rig = build([text_reply("never sent")], options={"memory_mode": mode})
    release, first_call, outcome = threading.Event(), threading.Event(), []

    class LateAgent:
        def run(self, *, ids: Any, system: Any, user_message: str, tools: Any, call_tool: Any):
            call_tool("calendar_list", {})
            first_call.set()
            release.wait(10)
            try:
                call_tool("calendar_list", {})
            except InteractionAborted as exc:
                outcome.append(exc)
            reply = {"role": "assistant", "content": "Late answer."}
            settings = {"model": "claude-haiku-5-5", "max_tokens": 4096}
            return agent_loop.ConversationResult(settings, [reply], [], 0.0, 1)

    async def leave() -> None:
        interaction = asyncio.ensure_future(
            rig.harness._interact(
                request("ingestion", "000001", HIKING), rig.app.host, LateAgent()
            )
        )
        assert await asyncio.to_thread(first_call.wait, 30)
        await asyncio.wait_for(interaction, timeout=0.2)

    with pytest.raises(TimeoutError):
        asyncio.run(leave())
    release.set()
    rig.harness._worker.call(lambda: None)
    assert len(outcome) == 1
    assert len(rig.app.calls) == 1
    assert rig.app.closed == rig.app.connections == 1
    assert writes == []


def test_a_keyboard_interrupt_in_an_app_call_ends_the_interaction_without_a_hang(
    build: Callable[..., Rig],
) -> None:
    uses = [("t1", "calendar_list", {}), ("t2", "calendar_list", {})]
    rig = build([tool_reply(uses), text_reply("never sent")])
    rig.app.replies.append(KeyboardInterrupt())
    outcome: list[BaseException] = []

    def interact() -> None:
        try:
            rig.harness.run_interaction(request("ingestion", "000001", HIKING))
        except BaseException as exc:  # noqa: BLE001 - the thread hands the error to the test
            outcome.append(exc)

    thread = threading.Thread(target=interact)
    thread.start()
    thread.join(30)
    assert not thread.is_alive()
    assert [type(exc) for exc in outcome] == [KeyboardInterrupt]
    assert len(rig.app.calls) == 1
    assert count(rig.store(), "memory_capture_turn") == 0
    rig.harness.close()


def test_close_twice_is_safe_and_a_closed_harness_opens_again(build: Callable[..., Rig]) -> None:
    rig = build([text_reply("One."), text_reply("Two.")])
    rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    rig.harness.close()
    rig.harness.close()
    rig.harness.run_interaction(request("ingestion", "000002", ASK))
    assert rig.harness.total_cost_usd("ingestion") == 2 * CALL_NANO / ledger.NANO
    assert count(rig.store(), "memory_capture_turn") == 4
    rig.harness.close()


def test_the_exit_hook_runs_before_the_thread_pools_stop_and_registers_once(
    build: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks: list[Callable[[], None]] = []
    monkeypatch.setattr(threading, "_register_atexit", hooks.append)
    rig = build([text_reply("One."), text_reply("Two.")])
    rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    rig.harness.close()
    rig.harness.run_interaction(request("ingestion", "000002", ASK))
    assert hooks == [rig.harness.close]
    rig.harness.close()


EXIT_SCRIPT = """
import os, sys
from tests.dolphinbench_stub import MessagesStub, text_reply
from tests.test_public_dolphinbench_adapter import FakeApp, request, HIKING
from memtrunk_benchmarks.dolphinbench.adapter import MemTrunkHarness

with MessagesStub([text_reply("One.")]) as stub:
    os.environ["MEMTRUNK_DOLPHINBENCH_BASE_URL"] = stub.url
    app = FakeApp()
    MemTrunkHarness({}, __import__("pathlib").Path(sys.argv[1]), host=app.host).run_interaction(
        request("ingestion", "000001", HIKING)
    )
"""


def test_a_process_that_ends_with_an_open_store_closes_it_without_an_error(tmp_path: Path) -> None:
    script = tmp_path / "exit_script.py"
    script.write_text(EXIT_SCRIPT, encoding="utf-8")
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path),
        "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
        "PYTHONDONTWRITEBYTECODE": "1",
        "MEMTRUNK_MEMORY_EXTENSIONS": "off",
        "MEMORY_EMBEDDING_PROVIDER": "none",
        "MEMORY_RERANKER_PROVIDER": "none",
        "MEMTRUNK_DOLPHINBENCH_API_KEY": KEY,
        "MEMTRUNK_DOLPHINBENCH_BUDGET_USD": "5",
    }
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "run")],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "Exception ignored" not in done.stderr, done.stderr
    assert "cannot schedule new futures" not in done.stderr


def test_freeze_is_refused_for_a_persona_with_no_ingestion_call(build: Callable[..., Rig]) -> None:
    rig = build([text_reply("Noted.")])
    with pytest.raises(dolphin_memory.MemoryHarnessError, match="no ingestion call"):
        rig.harness.freeze(PERSONA)
    assert not rig.store().exists()
    rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    with pytest.raises(dolphin_memory.MemoryHarnessError, match="alex: the ledger has no"):
        rig.harness.freeze("alex")
    assert not rig.frozen("alex").exists()
    assert rig.harness.freeze(PERSONA)["captured_turns"] == 2


def test_the_duration_covers_the_memory_calls(
    build: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = MemoryHarness.recall

    def slow(self: MemoryHarness, *args: Any, **kwargs: Any) -> Any:
        time.sleep(0.3)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MemoryHarness, "recall", slow)
    rig = build([text_reply("Noted.")])
    record = rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    assert record.duration_ms >= 300


def test_a_running_event_loop_is_refused_before_anything_starts(
    build: Callable[..., Rig], recwarn: pytest.WarningsRecorder
) -> None:
    rig = build([text_reply("never sent")])

    async def inside() -> Any:
        return rig.harness.run_interaction(request("ingestion", "000001", HIKING))

    with pytest.raises(RuntimeError, match="running event loop"):
        asyncio.run(inside())
    gc.collect()
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
    assert rig.stub.requests == []
    assert rig.app.connections == 0
    assert not (rig.work_dir / "ledger.jsonl").exists()


def test_an_unset_embedding_setting_reads_unset_and_the_note_gives_the_true_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("MEMORY_EMBEDDING_PROVIDER", "MEMORY_EMBEDDING_MODEL", "MEMORY_RERANKER_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    identity = MemTrunkHarness({}, tmp_path / "run").identity()
    assert identity["embedding_provider"] == "unset"
    assert identity["embedding_model"] == "unset"
    assert identity["reranker_provider"] == "unset"
    note = identity["memory_processing_note"]
    assert "no consolidation worker" in note
    assert "only queues" in note
    assert "No summarizer" in note
    assert "consolidation is off" not in note


@pytest.fixture
def clone(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = os.environ.get("DOLPHINBENCH_ROOT")
    if not root:
        pytest.skip("DOLPHINBENCH_ROOT does not name a DolphinBench clone")
    monkeypatch.syspath_prepend(root)
    try:
        yield Path(root)
    finally:
        for name in [n for n in sys.modules if n == "harness" or n.startswith("harness.")]:
            del sys.modules[name]


def test_recorded_messages_pass_the_dolphinbench_contract(
    build: Callable[..., Rig], clone: Path
) -> None:
    try:
        submission = importlib.import_module("harness.submission")
    except ImportError as exc:
        pytest.skip(f"harness.submission does not import: {exc}")
    uses = [("t1", "calendar_list", {"day": "mon"})]
    rig = build([text_reply("Noted."), tool_reply(uses, text="Checking."), text_reply("Done.")])
    ingested = rig.harness.run_interaction(request("ingestion", "000001", HIKING))
    submission.check_messages(ingested.messages, "adapter ingestion")
    submission.check_settings(ingested.settings, "adapter ingestion")
    assert [tool["name"] for tool in ingested.settings["tools"]] == ["calendar_list"]
    rig.harness.freeze(PERSONA)
    asked = request("tests", "001", ASK)
    record = rig.harness.run_interaction(asked)
    recorded = submission.check_messages(record.messages, "adapter test")
    submission.check_settings(record.settings, "adapter test")
    assert [(call["tool"], call["args"]) for call in recorded] == [
        ("calendar_list", {"day": "mon"})
    ]
    assert [m["content"] for m in record.messages if m["role"] == "user"] == [asked.dated_message]


def test_prepare_loads_the_adapter_without_a_model_call(tmp_path: Path, clone: Path) -> None:
    pytest.importorskip("tiktoken", reason="the clone imports tiktoken: install its requirements")
    output = tmp_path / "out"
    config = tmp_path / "run.yaml"
    config.write_text(
        json.dumps(
            {
                "release": str(clone),
                "output": str(output),
                "adapter": "memtrunk_benchmarks.dolphinbench.adapter:MemTrunkHarness",
                "options": {},
            }
        )
    )
    environment = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "PYTHONPATH": os.pathsep.join([str(clone), str(REPO_ROOT), str(REPO_ROOT / "memory")]),
    }
    done = subprocess.run(
        [sys.executable, "-m", "harness.runner", "prepare", "--config", str(config)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert '"model_calls": 0' in done.stdout
    assert "MemTrunk with claude-haiku-5-5, direct Messages API harness" in done.stdout
    assert (
        json.loads((output / "run.json").read_text())["configuration"]["adapter"]["arm"]
        == "memtrunk"
    )
    assert not (output / "ledger.jsonl").exists()
    assert not (output / "memtrunk").exists()
