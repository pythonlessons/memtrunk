"""The field ``own_rows_only`` on the wire, the refusal of unknown recall fields and the fields
that the clients of this repository send."""

from __future__ import annotations

import ast
import importlib.util
import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory.admin.wire import McpRecallArgs
from memtrunk_memory.shared.memory_service_wire import (
    HopServiceRequest,
    RecallServiceRequest,
    RecallServiceResponse,
    WireFormatError,
    WireModel,
)
from tests.service_support import AUTH
from tests.test_recall_loop_scope import PROJECT, QUESTION

# The wire.

_REQUEST_BYTES = (
    '{"user_id": "u", "project": null, "proxy_memory_enabled": true, "query_text": null, '
    '"deadline_ms": 0, "pin_key": null, "parent_pin_key": null, "session_id": null, '
    '"messages": null, "attribution_session_id": null, "agent_id": null, '
    '"parent_agent_id": null, "capture_unattributed_enabled": true, "is_side_request": false, '
    '"recall_query_consent": false}'
)
_REPLY_BYTES = (
    '{"block": null, "replay": [], "loop": null, "note_arm": "off", "tool_armed": false, '
    '"shed": false, "inject_scope": null}'
)


def test_a_request_and_a_reply_without_the_option_keep_their_bytes():
    assert json.dumps(RecallServiceRequest(user_id="u").to_wire_dict()) == _REQUEST_BYTES
    assert json.dumps(RecallServiceResponse().to_wire_dict()) == _REPLY_BYTES


def test_a_request_with_each_field_set_reads_back():
    request = RecallServiceRequest(
        user_id="u",
        project=PROJECT,
        proxy_memory_enabled=False,
        query_text=QUESTION,
        deadline_ms=5,
        pin_key="pin",
        parent_pin_key="parent",
        session_id="s",
        messages=[{"role": "user", "content": "q", "cache_control": {"type": "ephemeral"}}],
        attribution_session_id="a",
        agent_id="child",
        parent_agent_id="root",
        capture_unattributed_enabled=False,
        is_side_request=True,
        recall_query_consent=True,
        own_rows_only=True,
    )

    assert RecallServiceRequest.from_wire_dict(request.to_wire_dict()) == request


@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"top_k": "secret-value"}, "unknown key(s): 'top_k'"),
        ({"zz": 1, "aa": "secret-value"}, "unknown key(s): 'aa', 'zz'"),
        ({"own_rows_only": "secret-value"}, "invalid value(s) for: own_rows_only"),
        ({"a\nb\ud800": 1}, "unknown key(s): 'a\\nb\\ud800'"),
        ({"k" * 200: 1}, f"unknown key(s): '{'k' * 63}"),
    ],
    ids=["unknown_name", "two_names", "wrong_type", "odd_name", "long_name"],
)
def test_the_request_refuses_a_field_that_it_cannot_read(over, message):
    with pytest.raises(WireFormatError) as refused:
        RecallServiceRequest.from_wire_dict({"user_id": "u"} | over)

    assert str(refused.value).endswith(message)
    assert "secret-value" not in str(refused.value)


def test_the_error_of_many_unknown_fields_is_short():
    fields = {f"field_{number:04}{'x' * 500}": "secret-value" for number in range(1000)}

    with pytest.raises(WireFormatError) as refused:
        RecallServiceRequest.from_wire_dict({"user_id": "u"} | fields)

    text = str(refused.value)
    assert text.endswith("and 990 more") and "secret-value" not in text
    assert "'field_0000" in text and len(text) < 800 and text.isprintable()


def test_the_request_accepts_an_unknown_key_inside_a_message():
    message = {"role": "user", "content": "q", "later_key": 1}

    read = RecallServiceRequest.from_wire_dict({"user_id": "u", "messages": [message]})

    assert read.messages == [message]


def test_the_other_wire_models_ignore_an_unknown_key():
    assert RecallServiceResponse.from_wire_dict({"later_key": 1}) == RecallServiceResponse()
    assert HopServiceRequest.from_wire_dict({"user_id": "u", "query": "q", "later_key": 1})


def test_a_host_without_the_field_reads_each_reply():
    @dataclass(frozen=True, slots=True, kw_only=True)
    class Previous(WireModel):
        block: str | None = None

    reply = RecallServiceResponse(block="b", own_rows_only=True).to_wire_dict()

    assert Previous.from_wire_dict(reply) == Previous(block="b")
    assert RecallServiceResponse.from_wire_dict(reply).own_rows_only is True
    with pytest.raises(WireFormatError, match="own_rows_only"):
        RecallServiceResponse.from_wire_dict({"own_rows_only": "yes"})


async def test_the_route_answers_422_to_a_field_that_it_cannot_read(make_service):
    client = await make_service()

    async def post(body: str) -> Any:
        headers = AUTH | {"content-type": "application/json"}
        return await client.post("/v1/recall", headers=headers, content=body.encode())

    for body in (
        '{"user_id": "u", "top_k": "secret-value"}',
        '{"user_id": "u", "own_rows_only": "secret-value"}',
        '{"user_id": "u", "\\ud800": "secret-value"}',
    ):
        refused = await post(body)
        assert refused.status_code == 422 and "secret-value" not in refused.text
    applied = await post('{"user_id": "u", "own_rows_only": true}')
    assert applied.status_code == 200 and applied.json()["own_rows_only"] is True
    nested = await post('{"user_id": "u", "messages": [{"role": "user", "later_key": 1}]}')
    assert nested.status_code == 200 and "own_rows_only" not in nested.json()


# The clients of this repository.

# Each module that names the fields of a recall itself, with those fields. ``mcp_server`` and
# ``local_service`` pass the arguments of their client on and add no field.
_SENDERS = {
    "memtrunk_memory.hooks_cli": {("query", "project", "session_id")},
    "memtrunk_launcher": {("query", "project", "session_id")},
    "memtrunk_benchmarks._common": {("query", "project", "k")},
    "memtrunk_benchmarks.scale_bench": {("query", "project", "k")},
}


def _literal_recall_arguments(module: str) -> set[tuple[str, ...]]:
    """The keys of each dict that *module* writes after the name of the recall tool."""
    pytest.importorskip(module.split(".")[0], reason="ships beside memory/, not in it")
    spec = importlib.util.find_spec(module)
    assert spec is not None and spec.origin is not None
    found = set()
    for node in ast.walk(ast.parse(Path(spec.origin).read_text(encoding="utf-8"))):
        values = node.args if isinstance(node, ast.Call) else getattr(node, "elts", [])
        for name, arguments in pairwise(values):
            if isinstance(name, ast.Constant) and name.value == "memory_recall":
                if isinstance(arguments, ast.Dict):
                    found.add(tuple(ast.literal_eval(key) for key in arguments.keys if key))
    return found


@pytest.mark.parametrize("module", _SENDERS)
def test_a_client_of_this_repository_sends_only_known_fields(module):
    assert _literal_recall_arguments(module) == _SENDERS[module]
    for keys in _SENDERS[module]:
        assert set(keys) <= McpRecallArgs.model_fields.keys()


def test_the_fast_hook_call_is_a_known_recall():
    launcher = pytest.importorskip("memtrunk_launcher", reason="ships beside memory/, not in it")

    name, arguments = launcher._call({"hook": "recall", "query": "q"}, {"cwd": "/work/project-a"})

    assert name == "memory_recall" and arguments.keys() == {"query", "project", "session_id"}
    assert McpRecallArgs.model_validate(arguments).own_rows_only is False


def test_the_answer_benchmark_sends_only_known_fields():
    pytest.importorskip("memtrunk_benchmarks", reason="ships beside memory/, not in it")
    from memtrunk_benchmarks import _qa_selection

    arguments = _qa_selection.recall_arguments("q", k=3, max_chars=300)

    assert arguments.keys() == {"query", "project", "k", "max_chars"}
    assert arguments.keys() <= McpRecallArgs.model_fields.keys()
