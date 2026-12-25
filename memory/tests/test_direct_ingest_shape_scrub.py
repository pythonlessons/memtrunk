"""Direct ingest masks credential shapes in everything it stores: conversation turns, remembered
text, tool-use values and entity and concept names. Every secret below is a fake value that is built
from parts, so the repository secret scan finds no credential in this file."""

from __future__ import annotations

import json
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory import mcp_server
from memtrunk_memory.ingestion import direct_ingest
from memtrunk_memory.ingestion.direct_ingest import execute_service_ingest
from memtrunk_memory.shared.memory_service_wire import IngestServiceRequest
from memtrunk_memory.shared.models import (
    MemoryCaptureTurn,
    MemoryConcept,
    MemoryEntity,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.text_scrub import REDACTED, scrub_for_storage

JWT = "eyJ" + "a" * 20 + "." + "b" * 30 + "." + "c" * 30
AKIA = "AKIA" + "IOSFODNN7EXAMPLE"
PEM_BODY = "M" * 64
PEM = (
    "-----BEGIN "
    + "RSA PRIVATE KEY-----\n"
    + (PEM_BODY + "\n") * 3
    + "-----END "
    + "RSA PRIVATE KEY-----"
)
PASSWORD_VALUE = "Zz9!" * 5
PASSWORD_LINE = "PASSWORD=" + PASSWORD_VALUE
PREFIXED_KEY = "sk-" + "a1B2" * 6

SHAPES = [
    pytest.param(JWT, JWT, id="jwt"),
    pytest.param(AKIA, AKIA, id="akia"),
    pytest.param(PEM, PEM_BODY, id="pem-private-key"),
    pytest.param(PASSWORD_LINE, PASSWORD_VALUE, id="password-line"),
    pytest.param(PREFIXED_KEY, PREFIXED_KEY, id="prefix-pass-floor"),
]
HARMLESS = 'def f():\n    x=1\n    API_KEY=abc123\n    TOKEN=os.environ["X"]\n    return x'
ATTRIBUTE_SECRET = "SECRET_KEY=" + "settings." + "SECRET_KEY"
PROJECT = "/work/proj"


async def _tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    status, reply = await mcp_server.handle_payload(
        mcp_server.mcp_actor("u1"),
        "key-1",
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        },
    )
    assert status == 200 and "result" in reply, reply
    assert reply["result"]["isError"] is False, reply
    return reply["result"]


def _request(turns: list[dict[str, Any]], **fields: Any) -> IngestServiceRequest:
    return IngestServiceRequest(
        user_id="u1",
        project=PROJECT,
        session_id="s1",
        turns=turns,
        check_capture_consent=False,
        **fields,
    )


async def _inbox() -> list[MemoryCaptureTurn]:
    async with get_memory_sessionmaker()() as session:
        return list(await session.scalars(select(MemoryCaptureTurn).order_by(MemoryCaptureTurn.id)))


async def _memories() -> list[str]:
    async with get_memory_sessionmaker()() as session:
        return list(await session.scalars(select(SessionMemory.content)))


@pytest.mark.parametrize(("secret", "leaked"), SHAPES)
async def test_mcp_capture_turn_masks_the_shape_in_the_stored_row(
    db_engine, secret: str, leaked: str
) -> None:
    content = f"before {secret} after"
    await _tool(
        "memory_capture_turn",
        {"session_id": "s1", "project": PROJECT, "turns": [{"role": "user", "content": content}]},
    )
    (row,) = await _inbox()
    assert leaked not in row.content
    assert REDACTED in row.content
    assert row.content.startswith("before ")
    assert row.content.endswith(" after")


@pytest.mark.parametrize(("secret", "leaked"), SHAPES)
async def test_ingest_endpoint_masks_the_shape_in_the_stored_row(
    db_engine, secret: str, leaked: str
) -> None:
    turns = [{"role": "assistant", "content": f"use {secret} now"}]
    await execute_service_ingest(_request(turns))
    (row,) = await _inbox()
    assert leaked not in row.content
    assert REDACTED in row.content
    assert row.content.startswith("use ")
    assert row.content.endswith(" now")


@pytest.mark.parametrize(("secret", "leaked"), SHAPES)
async def test_memory_remember_masks_the_shape_in_the_stored_memory(
    db_engine, secret: str, leaked: str
) -> None:
    await _tool(
        "memory_remember", {"content": f"the deploy secret is {secret} today", "project": PROJECT}
    )
    (content,) = await _memories()
    assert leaked not in content
    assert REDACTED in content
    assert content.startswith("the deploy secret is ")


async def test_remembered_entity_and_concept_names_are_masked(db_engine) -> None:
    await _tool(
        "memory_remember",
        {
            "content": "A fact about the vault.",
            "project": PROJECT,
            "entities": [f"vault {PASSWORD_LINE}", {"name": f"jwt {JWT}", "entity_type": "thing"}],
            "concepts": [f"cred {AKIA}"],
        },
    )
    async with get_memory_sessionmaker()() as session:
        entities = list(await session.scalars(select(MemoryEntity)))
        concepts = list(await session.scalars(select(MemoryConcept.concept)))
    names = " ".join(f"{entity.name} {entity.normalizedName}" for entity in entities).lower()
    assert PASSWORD_VALUE.lower() not in names
    assert JWT.lower() not in names
    assert any(entity.name == f"vault PASSWORD={REDACTED}" for entity in entities)
    assert [AKIA in concept for concept in concepts] == [False]
    assert any(REDACTED in concept for concept in concepts)


async def test_tool_use_values_are_masked_and_the_stored_json_parses(db_engine) -> None:
    tool_uses = [
        {
            "name": "Bash",
            "input": {
                "command": f"export {PASSWORD_LINE}",
                "headers": ["ok", f"token {JWT}", {"deep": f"aws {AKIA}", "n": 3, "flag": True}],
                "key": PREFIXED_KEY,
                "note": None,
            },
        }
    ]
    turns = [{"role": "assistant", "content": "ran it", "tool_uses": tool_uses}]
    await execute_service_ingest(_request(turns))
    (row,) = await _inbox()
    stored = json.loads(row.toolUses)
    command = stored[0]["input"]["command"]
    assert command == f"export PASSWORD={REDACTED}"
    deep = stored[0]["input"]["headers"][2]
    assert stored[0]["input"]["headers"][0] == "ok"
    assert REDACTED in stored[0]["input"]["headers"][1]
    assert (deep["n"], deep["flag"], stored[0]["input"]["note"]) == (3, True, None)
    for leaked in (PASSWORD_VALUE, JWT, AKIA, PREFIXED_KEY):
        assert leaked not in row.toolUses


async def test_a_shape_that_ends_at_an_escaped_quote_leaves_the_tool_use_json_valid(
    db_engine,
) -> None:
    value = f"echo {PASSWORD_LINE}" + '"'
    encoded = json.dumps([{"command": value}], separators=(",", ":"))
    assert json.loads(scrub_for_storage(encoded)) == [{"command": f'echo PASSWORD={REDACTED}"'}]
    # A key block with no footer takes the closing quote with it, so the scrub reads decoded text.
    block = json.dumps(["-----BEGIN PRIVATE " + "KEY-----"])
    with pytest.raises(json.JSONDecodeError):
        json.loads(scrub_for_storage(block))

    turns = [{"role": "assistant", "content": "ran it", "tool_uses": [{"command": value}]}]
    await execute_service_ingest(_request(turns))
    (row,) = await _inbox()
    assert json.loads(row.toolUses) == [{"command": f'echo PASSWORD={REDACTED}"'}]


async def test_a_tool_use_key_is_scrubbed_too(db_engine) -> None:
    turns = [{"role": "assistant", "content": "ran it", "tool_uses": [{PREFIXED_KEY: "v"}]}]
    await execute_service_ingest(_request(turns))
    (row,) = await _inbox()
    assert json.loads(row.toolUses) == [{REDACTED: "v"}]


async def test_harmless_code_survives_byte_for_byte_in_capture_and_remember(db_engine) -> None:
    await execute_service_ingest(_request([{"role": "user", "content": HARMLESS}]))
    await execute_service_ingest(_request([{"role": "user", "content": HARMLESS}], remember=True))
    (row,) = await _inbox()
    assert row.content == HARMLESS
    assert await _memories() == [HARMLESS]


async def test_secret_key_assigned_from_an_attribute_is_a_known_false_positive_and_masked(
    db_engine,
) -> None:
    turns = [{"role": "user", "content": f"in settings.py: {ATTRIBUTE_SECRET}"}]
    await execute_service_ingest(_request(turns))
    (row,) = await _inbox()
    assert row.content == f"in settings.py: SECRET_KEY={REDACTED}"


async def test_a_replayed_turn_without_a_turn_id_is_stored_once(db_engine) -> None:
    turns = [{"role": "user", "content": f"key {PASSWORD_LINE}", "ts": "2026-01-01T00:00:00Z"}]
    first = await execute_service_ingest(_request(turns))
    second = await execute_service_ingest(_request(turns))
    assert (first.ingested_turns, second.ingested_turns, second.skipped_duplicates) == (1, 0, 1)
    assert len(await _inbox()) == 1


async def test_a_scrub_failure_stores_nothing(db_engine, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(text: str) -> str:
        raise MemoryError("scrub failed")

    monkeypatch.setattr(direct_ingest, "scrub_for_storage", boom)
    with pytest.raises(MemoryError):
        await execute_service_ingest(_request([{"role": "user", "content": "hello"}]))
    assert await _inbox() == []


async def test_a_json_text_in_a_turn_is_masked_behind_an_escaped_break(db_engine) -> None:
    token = "gh" + "p_" + "a1B2" * 9
    output = f"line one\n{PREFIXED_KEY}\t{token}\r\n{PASSWORD_LINE}\n{AKIA}\nlast line"
    text = json.dumps({"stdout": output})
    tool_uses = [{"name": "Bash", "result": text}]
    await execute_service_ingest(
        _request([{"role": "assistant", "content": text, "tool_uses": tool_uses}])
    )
    (row,) = await _inbox()
    masked = f"line one\n{REDACTED}\t{REDACTED}\r\nPASSWORD={REDACTED}\n{REDACTED}\nlast line"
    assert json.loads(row.content) == {"stdout": masked}
    assert json.loads(json.loads(row.toolUses)[0]["result"]) == {"stdout": masked}
