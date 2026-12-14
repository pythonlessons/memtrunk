"""The MCP ``initialize`` result carries static ``instructions``, and the two pull tools say when to run.

A client that has no hooks learns from this text and from the tool descriptions when to call
``memory_recall`` and ``memory_remember``. The text is the same for every caller on both transports.
"""

from __future__ import annotations

import io
import json
from typing import Any

import pytest

from memtrunk_memory import auth, hooks_cli, mcp_server
from memtrunk_memory.admin.mcp import MCP_INSTRUCTIONS, tool_definitions
from tests.service_support import ServiceFactory

PINNED_RECALL_PHRASE = "anything that may depend on the user's earlier work or preferences"
PROTOCOL_CASES = [
    ("2025-03-26", "2025-03-26"),
    ("2024-11-05", "2024-11-05"),
    ("1999-01-01", "2025-03-26"),
    (None, "2025-03-26"),
]


def _initialize(version: str | None) -> dict[str, Any]:
    params = {"protocolVersion": version} if version else {}
    return {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": params}


async def _stdio_initialize(version: str | None) -> dict[str, Any]:
    stdout = io.StringIO()
    stdin = io.StringIO(json.dumps(_initialize(version)) + "\n")
    await hooks_cli.run_mcp_stdio(hooks_cli.local_transport("u1"), stdin, stdout)
    return json.loads(stdout.getvalue())["result"]


async def _result(version: str | None) -> dict[str, Any]:
    status, reply = await mcp_server.handle_payload(
        mcp_server.mcp_actor("u1"), "key-1", _initialize(version)
    )
    assert status == 200, reply
    return reply["result"]


async def _tool_descriptions() -> dict[str, str]:
    status, reply = await mcp_server.handle_payload(
        mcp_server.mcp_actor("u1"), "key-1", {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
    )
    assert status == 200, reply
    return {tool["name"]: tool["description"] for tool in reply["result"]["tools"]}


@pytest.mark.parametrize(("asked", "answered"), PROTOCOL_CASES)
async def test_initialize_carries_the_static_instructions(asked: str | None, answered: str) -> None:
    result = await _result(asked)
    assert result["protocolVersion"] == answered
    assert set(result) == {"protocolVersion", "capabilities", "serverInfo", "instructions"}
    assert isinstance(result["instructions"], str)
    assert result["instructions"] == MCP_INSTRUCTIONS


@pytest.mark.parametrize(("asked", "answered"), PROTOCOL_CASES)
async def test_the_stdio_loop_sends_the_same_instructions(asked: str | None, answered: str) -> None:
    result = await _stdio_initialize(asked)
    assert result["protocolVersion"] == answered
    assert result["instructions"] == MCP_INSTRUCTIONS


PINNED_INSTRUCTIONS = (
    "MemTrunk memory holds the user's durable facts, preferences and project history. "
    "Call memory_recall at the start of a conversation. "
    "Call it also before you answer anything that may depend on earlier work or preferences. "
    "Call memory_remember when the user states a durable preference, decision, fact or procedure. "
    "This server saves and recalls memory only when you call a tool."
)


def test_the_instructions_text_is_pinned_word_for_word() -> None:
    assert MCP_INSTRUCTIONS == PINNED_INSTRUCTIONS


async def test_the_http_transport_sends_the_same_instructions(make_service: ServiceFactory) -> None:
    client = await make_service()
    created = await auth.create_service_api_key(user_id="mcp-user")
    headers = {"Authorization": f"Bearer {created.key}"}
    reply = await client.post("/mcp", headers=headers, json=_initialize("2025-03-26"))
    result = reply.json()["result"]
    assert set(result) == {"protocolVersion", "capabilities", "serverInfo", "instructions"}
    assert result["instructions"] == MCP_INSTRUCTIONS


def test_the_instructions_are_short_and_name_both_pull_tools() -> None:
    assert MCP_INSTRUCTIONS.strip() and len(MCP_INSTRUCTIONS) <= 600
    assert "memory_recall" in MCP_INSTRUCTIONS and "memory_remember" in MCP_INSTRUCTIONS
    assert "start of a conversation" in MCP_INSTRUCTIONS
    assert "durable preference, decision, fact or procedure" in MCP_INSTRUCTIONS


async def test_the_instructions_name_tools_the_server_lists() -> None:
    listed = await _tool_descriptions()
    assert {"memory_recall", "memory_remember"} <= set(listed)


def test_the_instructions_hold_no_user_data_and_no_absolute_claim() -> None:
    assert not any(char.isdigit() for char in MCP_INSTRUCTIONS)
    for forbidden in ("@", "http", "/", "\\", "user_id", "always"):
        assert forbidden not in MCP_INSTRUCTIONS.lower()


async def test_the_instructions_are_identical_for_two_callers_and_two_calls() -> None:
    first = (await _result("2025-03-26"))["instructions"]
    status, reply = await mcp_server.handle_payload(
        mcp_server.mcp_actor("another-user"), "key-2", _initialize("2025-03-26")
    )
    assert status == 200
    assert reply["result"]["instructions"] == first == (await _result(None))["instructions"]


async def test_the_pull_tool_descriptions_say_when_to_call_them() -> None:
    listed = await _tool_descriptions()
    assert "start of a conversation" in listed["memory_recall"]
    assert PINNED_RECALL_PHRASE in listed["memory_recall"]
    assert "durable preference, decision, fact or procedure" in listed["memory_remember"]


def test_every_tool_description_is_a_non_empty_string() -> None:
    assert len(definitions := tool_definitions()) == 7
    assert all(isinstance(tool["description"], str) and tool["description"] for tool in definitions)
