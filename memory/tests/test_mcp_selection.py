"""MCP and hook recall with the local selection gate.

The artifact is the stand-in of ``tests/selection_stub.py``. Recall is a double that answers like the
real one: a call with the plan's overrides gets the whole pool and fills the query vector, and an
original call gets the top ``k`` rows plus one joined row. That joined row shows that the rows
delivered after a failed gate come from a second, original recall and not from a cut of the pool.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory import hooks_cli, mcp_server
from memtrunk_memory.admin import mcp as mcp_admin
from memtrunk_memory.admin.wire import McpRecallArgs
from memtrunk_memory.injection import injection as injection_module
from memtrunk_memory.injection import local_selection as ls
from memtrunk_memory.injection import recall_injection as ri
from memtrunk_memory.retrieval.recall import effective_max_per_session
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared import selection_artifact as art
from memtrunk_memory.shared.selection import Selection
from memtrunk_memory.shared.selection_scoring import SelectionError
from tests.selection_stub import needs_numpy
from tests.settings_support import reset_settings_caches
from tests.test_extension_selection_seam import _RecordingProvider
from tests.test_local_selection import _install, _knob, _vector

PROJECT = "/work/proj"
QUESTION = "how does the tunnel script restart the proxy"
POOL_IDS = [1, 2, 3, 4, 5, 6]
JOINED_ID = 99
NONE_KEPT, ONE_KEPT, TWO_KEPT, FOUR_KEPT, ALL_KEPT = 19, 10, 6, 1, 3
KEPT_BY_QUERY = {
    NONE_KEPT: [],
    ONE_KEPT: [1],
    TWO_KEPT: [1, 3],
    FOUR_KEPT: [2, 5, 6, 3],
}


def _row(row_id: int, *, size: int | None = None) -> dict[str, Any]:
    return {
        "id": row_id,
        "sessionId": f"s{row_id}",
        "ts": "2026-07-10T09:00:00.000Z",
        "role": "user",
        "content": f"row {row_id} about the tunnel script" + " x" * ((size or 0) // 2),
        "tier": "episodic",
        "score": round(1 - row_id / 10, 2),
    }


class _Recall:
    """The recall double. ``wide`` and ``original`` list the arguments of each kind of call."""

    def __init__(self) -> None:
        self.query_vector: list[float] | None = _vector(FOUR_KEPT)
        self.pool_ids = POOL_IDS
        self.size: int | None = None
        self.wide: list[dict[str, Any]] = []
        self.original: list[dict[str, Any]] = []

    async def __call__(self, *_args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        pool = [_row(row_id, size=self.size) for row_id in self.pool_ids]
        if "pool_k" in kwargs:
            self.wide.append(kwargs)
            if self.query_vector is not None:
                kwargs["query_vector_out"][:] = self.query_vector
            kwargs["pool_out"].extend(self.pool_ids)
            kwargs["features_out"].update(
                {1: {"denseScore": 0.8, "lexicalScore": 2.5, "lexicalRank": 1}}
            )
            return pool
        self.original.append(kwargs)
        return [*pool[: kwargs["k"]], _row(JOINED_ID, size=self.size)]


@pytest.fixture(autouse=True)
def no_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with extensions off, as CI does, whatever the machine sets."""
    monkeypatch.setenv(extensions.ENV_VAR, "off")


@pytest.fixture
def recall(monkeypatch: pytest.MonkeyPatch) -> _Recall:
    double = _Recall()
    monkeypatch.setattr(ri, "recall", double)
    monkeypatch.setattr(ri, "now_iso", lambda: "2026-10-01T00:00:00.000Z")
    return double


@pytest.fixture
def persisted(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def persist(**kwargs: Any) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(ri, "_persist_mcp_recall", persist)
    return calls


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fetch(_sessionmaker: Any, *, user_id: str, ids: list[int]) -> dict[int, list[float]]:
        return {row_id: _vector(100 + row_id) for row_id in ids}

    monkeypatch.setattr(ls, "current_embedder_model", lambda: art.ENCODER_NAME)
    monkeypatch.setattr(ls, "fetch_owner_vectors", fetch)
    monkeypatch.setattr(ls, "get_memory_sessionmaker", lambda: None)


@pytest.fixture
def gate_on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stored: None, db_engine: Any) -> None:
    _install(tmp_path, monkeypatch)
    _knob(monkeypatch, "on")


@pytest.fixture
def gate_off(monkeypatch: pytest.MonkeyPatch, db_engine: Any) -> None:
    _knob(monkeypatch, None)


async def _recall_tool(arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    call = {"query": QUESTION, "project": PROJECT, **(arguments or {})}
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "memory_recall", "arguments": call},
    }
    status, reply = await mcp_server.handle_payload(mcp_server.mcp_actor("u1"), "key-1", message)
    assert status == 200 and "result" in reply, reply
    await ri.drain_pending_writes()
    return reply["result"]


def _ids(result: dict[str, Any]) -> list[int]:
    return [item["id"] for item in result["structuredContent"]["items"]]


def _selection(result: dict[str, Any]) -> dict[str, Any]:
    return result["structuredContent"]["selection"]


def _original_result(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The result that the original code builds for *rows*, written without the code under test."""
    block = injection_module.build_recalled_memory_block_with_ids(rows, now=None)
    return {
        "items": [
            {field: row.get(field) for field in ri._MCP_ITEM_FIELDS} | {"shared": False}
            for row in rows
        ],
        "formatted": block.text or "",
        "project": PROJECT,
        "scopeBlocked": False,
    }


def _control(count: int = 10) -> list[dict[str, Any]]:
    return [*(_row(row_id) for row_id in POOL_IDS[:count]), _row(JOINED_ID)]


def _structured_without_clock(result: dict[str, Any]) -> dict[str, Any]:
    structured = dict(result["structuredContent"])
    structured["formatted"] = "\n".join(
        line for line in structured["formatted"].splitlines() if "current date" not in line
    )
    return structured


async def test_with_selection_off_the_result_is_the_original_one(
    gate_off: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    result = await _recall_tool()
    expected = _original_result(_control())
    assert _structured_without_clock(result) == _structured_without_clock(
        {"structuredContent": expected}
    )
    assert "selection" not in result["structuredContent"]
    assert result["content"][0]["text"] == result["structuredContent"]["formatted"]
    assert [call["k"] for call in recall.original] == [10] and recall.wide == []
    assert persisted[0]["rendered_ids"] == [*POOL_IDS, JOINED_ID]
    assert [row["id"] for row in persisted[0]["rows"]] == [*POOL_IDS, JOINED_ID]


async def test_with_selection_off_a_client_k_is_the_recall_k(
    gate_off: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    result = await _recall_tool({"k": 3})
    assert [call["k"] for call in recall.original] == [3]
    assert _ids(result) == [1, 2, 3, JOINED_ID]
    assert "selection" not in result["structuredContent"]


async def test_with_selection_off_the_provider_is_never_loaded(
    gate_off: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []
    monkeypatch.setattr(ri, "local_selection_provider", lambda: loaded.append("load"))
    await _recall_tool()
    assert loaded == []


@needs_numpy
async def test_an_extension_provider_keeps_the_original_path(
    gate_on: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []
    real = ri.local_selection_provider
    monkeypatch.setattr(ri, "local_selection_provider", lambda: loaded.append("load") or real())
    monkeypatch.delenv(extensions.ENV_VAR)
    extension = _RecordingProvider([_row(1), _row(2)])
    monkeypatch.setattr(
        extensions, "_registered", [extensions.MemoryExtension(selection=extension)]
    )
    result = await _recall_tool()
    assert loaded == [] and extension.calls == []
    assert "selection" not in result["structuredContent"]
    assert _structured_without_clock(result) == _structured_without_clock(
        {"structuredContent": _original_result(_control())}
    )
    assert recall.wide == [] and [call["k"] for call in recall.original] == [10]


@needs_numpy
@pytest.mark.parametrize("query", list(KEPT_BY_QUERY))
async def test_the_gate_chooses_the_kept_rows_in_score_order(
    query: int, gate_on: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    recall.query_vector = _vector(query)
    result = await _recall_tool()
    kept = KEPT_BY_QUERY[query]
    assert _ids(result) == kept
    text = result["structuredContent"]["formatted"]
    assert [f"row {row_id} about" in text for row_id in POOL_IDS] == [
        row_id in kept for row_id in POOL_IDS
    ]
    assert JOINED_ID not in _ids(result)
    selection = _selection(result)
    assert selection["applied"] is True
    assert (selection["pool"], selection["kept"]) == (len(POOL_IDS), len(kept))
    assert selection["reason"] == (None if kept else "gate_empty")
    assert isinstance(selection["scoreMs"], float) and selection["scoreMs"] >= 0
    assert recall.original == [] and len(recall.wide) == 1
    assert [row["id"] for row in persisted[0]["rows"]] == kept
    assert persisted[0]["rendered_ids"] == kept


@needs_numpy
async def test_the_number_kept_changes_from_one_query_to_the_next(
    gate_on: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    sizes = []
    for query in (NONE_KEPT, ONE_KEPT, TWO_KEPT, FOUR_KEPT, ALL_KEPT):
        recall.query_vector = _vector(query)
        sizes.append(_selection(await _recall_tool())["kept"])
    assert sizes == [0, 1, 2, 4, 6]


@needs_numpy
async def test_a_gate_that_keeps_nothing_delivers_nothing(
    gate_on: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    recall.query_vector = _vector(NONE_KEPT)
    result = await _recall_tool()
    structured = result["structuredContent"]
    assert (structured["items"], structured["formatted"]) == ([], "")
    assert _selection(result) == {
        "applied": True,
        "pool": 6,
        "kept": 0,
        "reason": "gate_empty",
        "scoreMs": _selection(result)["scoreMs"],
        "packOrder": True,
    }
    assert result["content"][0]["text"] == "No relevant memories found."
    assert (persisted[0]["rows"], persisted[0]["rendered_ids"]) == ([], [])
    assert persisted[0]["block_chars"] == 0


@needs_numpy
async def test_a_client_k_cuts_the_kept_rows_in_score_order(
    gate_on: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    recall.query_vector = _vector(FOUR_KEPT)
    assert _ids(await _recall_tool()) == [2, 5, 6, 3]
    cut = await _recall_tool({"k": 2})
    assert _ids(cut) == [2, 5]
    assert (_selection(cut)["kept"], _selection(cut)["applied"]) == (4, True)
    assert "row 6 about" not in cut["structuredContent"]["formatted"]
    assert _ids(await _recall_tool({"k": 9})) == [2, 5, 6, 3]
    assert [row["id"] for row in persisted[1]["rows"]] == [2, 5]
    assert persisted[1]["rendered_ids"] == [2, 5]


@needs_numpy
async def test_the_character_budget_cuts_the_kept_rows(
    gate_on: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recall.query_vector = _vector(ALL_KEPT)
    whole = await _recall_tool()
    assert len(_ids(whole)) == 6
    budget = 260
    monkeypatch.setattr(ls, "MIN_INJECTION_CHARS", budget)
    monkeypatch.setenv("MEMORY_INJECTION_MAX_CHARS", str(budget))
    reset_settings_caches()
    cut = await _recall_tool()
    assert 0 < len(_ids(cut)) < 6
    assert _ids(cut) == _ids(whole)[: len(_ids(cut))]
    assert _selection(cut)["kept"] == 6
    assert persisted[-1]["rendered_ids"] and set(persisted[-1]["rendered_ids"]) == set(_ids(cut))
    for row_id in _ids(whole)[len(_ids(cut)) :]:
        assert f"row {row_id} about" not in cut["structuredContent"]["formatted"]


@needs_numpy
async def test_an_unsupported_budget_gives_the_original_result_and_says_why(
    gate_on: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_INJECTION_MAX_CHARS", "4000")
    reset_settings_caches()
    result = await _recall_tool()
    assert _selection(result) == {
        "applied": False,
        "pool": 0,
        "kept": 0,
        "reason": "no_plan",
        "scoreMs": 0.0,
        "packOrder": False,
    }
    assert recall.wide == [] and [call["k"] for call in recall.original] == [10]
    assert _ids(result) == [*POOL_IDS, JOINED_ID]


async def _failing_select(*_args: Any, **_kwargs: Any) -> Selection | None:
    raise RuntimeError("scorer failed")


async def _slow_select(*_args: Any, **_kwargs: Any) -> Selection | None:
    raise SelectionError("deadline")


async def _refusing_select(*_args: Any, **_kwargs: Any) -> Selection | None:
    return None


@needs_numpy
@pytest.mark.parametrize(
    ("select", "reason"),
    [(_failing_select, "error"), (_slow_select, "deadline"), (_refusing_select, "refused")],
)
async def test_a_gate_that_fails_delivers_the_rows_of_the_original_call(
    select: Any,
    reason: str,
    gate_on: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ls.LocalSelectionProvider, "select", select)
    failed = await _recall_tool({"k": 4})
    selection = _selection(failed)
    assert (selection["applied"], selection["kept"], selection["reason"]) == (False, 0, reason)
    assert selection["pool"] == len(POOL_IDS)
    assert len(recall.wide) == 1 and [call["k"] for call in recall.original] == [4]
    _knob(monkeypatch, "off")
    original = await _recall_tool({"k": 4})
    assert "selection" not in original["structuredContent"]
    assert _structured_without_clock(failed) | {"selection": None} == _structured_without_clock(
        original
    ) | {"selection": None}
    assert _ids(failed) == [1, 2, 3, 4, JOINED_ID]
    assert persisted[0]["rendered_ids"] == persisted[1]["rendered_ids"]


@needs_numpy
async def test_a_missing_query_vector_gives_the_original_result(
    gate_on: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recall.query_vector = None
    result = await _recall_tool()
    selection = _selection(result)
    assert (selection["applied"], selection["kept"]) == (False, 0)
    assert selection["reason"] == "no_query_vector" and selection["pool"] == len(POOL_IDS)
    assert _ids(result) == [*POOL_IDS, JOINED_ID] and len(recall.original) == 1
    _knob(monkeypatch, "off")
    original = await _recall_tool()
    assert "selection" not in original["structuredContent"]
    assert _structured_without_clock(result) | {"selection": None} == _structured_without_clock(
        original
    ) | {"selection": None}


@needs_numpy
async def test_a_different_encoder_gives_the_original_result(
    gate_on: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ls, "current_embedder_model", lambda: "another-model")
    result = await _recall_tool()
    assert _selection(result)["reason"] == "no_plan" and recall.wide == []
    assert _ids(result) == [*POOL_IDS, JOINED_ID]


@needs_numpy
async def test_the_first_load_runs_in_a_worker_thread(
    gate_on: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_thread = threading.get_ident()
    loaded_in: list[int] = []
    real = ri.local_selection_provider

    def load() -> Any:
        loaded_in.append(threading.get_ident())
        return real()

    monkeypatch.setattr(ri, "local_selection_provider", load)
    await _recall_tool()
    assert loaded_in and loop_thread not in loaded_in


async def test_with_no_artifact_the_knob_on_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    db_engine: Any,
) -> None:
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {"0" * 64: 10})
    _knob(monkeypatch, "on")
    result = await _recall_tool()
    assert "selection" not in result["structuredContent"]
    assert _ids(result) == [*POOL_IDS, JOINED_ID] and recall.wide == []


class _Hook:
    def __init__(self) -> None:
        self.arguments: list[dict[str, Any]] = []

    @contextlib.asynccontextmanager
    async def transport(self, _args: argparse.Namespace) -> AsyncIterator[Any]:
        async def send(message: dict[str, Any]) -> Any:
            self.arguments.append(message["params"]["arguments"])
            return await mcp_server.handle_payload(mcp_server.mcp_actor("u1"), "key-1", message)

        yield send


async def _run_recall_hook(monkeypatch: pytest.MonkeyPatch) -> tuple[_Hook, str]:
    hook = _Hook()
    monkeypatch.setattr(hooks_cli, "_transport", hook.transport)
    args = argparse.Namespace(
        hook_command="recall",
        project=PROJECT,
        session_id="hook-s",
        query=QUESTION,
        url="http://memory.invalid",
        raw=True,
        user_id="u1",
    )
    printed: list[str] = []
    monkeypatch.setattr("builtins.print", lambda *a, **_k: printed.append(" ".join(map(str, a))))
    await hooks_cli._run_hook(args, {})
    await ri.drain_pending_writes()
    return hook, "".join(printed)


@needs_numpy
async def test_the_recall_hook_sends_no_k_and_prints_what_the_gate_kept(
    gate_on: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recall.query_vector = _vector(TWO_KEPT)
    hook, printed = await _run_recall_hook(monkeypatch)
    assert "k" not in hook.arguments[0]
    assert "row 1 about" in printed and "row 3 about" in printed and "row 2 about" not in printed
    assert [row["id"] for row in persisted[0]["rows"]] == [1, 3]


async def test_the_recall_hook_with_selection_off_prints_the_original_rows(
    gate_off: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hook, printed = await _run_recall_hook(monkeypatch)
    assert "k" not in hook.arguments[0] and [call["k"] for call in recall.original] == [10]
    assert f"row {JOINED_ID} about" in printed


def _k_schema() -> dict[str, Any]:
    tool = next(t for t in mcp_admin.tool_definitions() if t["name"] == "memory_recall")
    return tool["inputSchema"]["properties"]["k"]


def test_the_tool_schema_leaves_the_default_k_to_the_host() -> None:
    k = _k_schema()
    assert "default" not in k
    assert (k["minimum"], k["maximum"]) == (1, 50)
    assert "MEMORY_MCP_DEFAULT_K" in k["description"]


def test_the_tool_schema_maximum_follows_the_cap_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_MCP_MAX_K", "20")
    reset_settings_caches()
    assert _k_schema()["maximum"] == 20
    hooks_cli.use_local_engine_recall_defaults()
    assert _k_schema()["maximum"] == 20
    monkeypatch.delenv("MEMORY_MCP_MAX_K")
    reset_settings_caches()
    hooks_cli.use_local_engine_recall_defaults()
    assert _k_schema()["maximum"] == 150


async def test_the_tools_list_over_the_protocol_advertises_the_cap_of_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hooks_cli.use_local_engine_recall_defaults()
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    _, reply = await mcp_server.handle_payload(mcp_server.mcp_actor("u1"), None, message)
    recall_tool = next(t for t in reply["result"]["tools"] if t["name"] == "memory_recall")
    assert recall_tool["inputSchema"]["properties"]["k"]["maximum"] == 150


async def _recall_call(arguments: dict[str, Any]) -> dict[str, Any]:
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "memory_recall", "arguments": {"query": QUESTION, **arguments}},
    }
    _, reply = await mcp_server.handle_payload(mcp_server.mcp_actor("u1"), "key-1", message)
    return reply


@pytest.mark.parametrize(("local", "ok", "refused"), [(False, 50, 51), (True, 150, 151)])
async def test_the_call_boundary_refuses_a_k_above_the_cap_of_the_host(
    local: bool,
    ok: int,
    refused: int,
    gate_off: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
) -> None:
    if local:
        hooks_cli.use_local_engine_recall_defaults()
    assert "result" in await _recall_call({"project": PROJECT, "k": ok})
    reply = await _recall_call({"project": PROJECT, "k": refused})
    assert reply["error"]["code"] == -32602
    assert reply["error"]["message"] == (
        f"Invalid arguments (k: k is above {ok}, the largest k that memory_recall accepts. "
        "MEMORY_MCP_MAX_K sets this limit)"
    )
    assert [call["k"] for call in recall.original] == [ok]


async def test_the_cap_setting_lowers_an_explicit_k_without_the_gate(
    gate_off: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_MCP_MAX_K", "20")
    reset_settings_caches()
    await ri.execute_mcp_recall(user_id="u1", query=QUESTION, project=PROJECT, k=100)
    await ri.execute_mcp_recall(user_id="u1", query=QUESTION, project=PROJECT, k=7)
    assert [call["k"] for call in recall.original] == [20, 7]


async def test_a_default_k_above_the_cap_is_lowered_to_the_cap(
    gate_off: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_MCP_DEFAULT_K", "100")
    monkeypatch.setenv("MEMORY_MCP_MAX_K", "20")
    reset_settings_caches()
    await _recall_tool()
    assert [call["k"] for call in recall.original] == [20]


async def test_the_service_cap_is_fifty_for_a_direct_call(
    gate_off: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    await ri.execute_mcp_recall(user_id="u1", query=QUESTION, project=PROJECT, k=60)
    assert [call["k"] for call in recall.original] == [50]


async def test_the_local_engine_asks_for_a_hundred_fifty_rows_when_a_call_sends_no_k(
    gate_off: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    hooks_cli.use_local_engine_recall_defaults()
    await _recall_tool()
    assert [call["k"] for call in recall.original] == [150]


@needs_numpy
@pytest.mark.parametrize(("k", "delivered"), [(None, 260), (100, 100), (200, 150)])
async def test_with_the_gate_on_the_local_cap_cuts_the_kept_rows_of_an_explicit_k(
    k: int | None,
    delivered: int,
    gate_on: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kept = [_row(number) for number in range(1, 261)]

    async def gate(
        *_args: Any, **_kwargs: Any
    ) -> tuple[list[dict[str, Any]], bool, dict[str, Any]]:
        field = {"applied": True, "pool": 260, "kept": 260, "reason": None, "scoreMs": 0.0}
        return kept, False, field | {"packOrder": False}

    monkeypatch.setattr(ri, "_mcp_gate", gate)
    hooks_cli.use_local_engine_recall_defaults()
    result = await ri.execute_mcp_recall(user_id="u1", query=QUESTION, project=PROJECT, k=k)
    assert len(result["items"]) == delivered


async def test_a_service_style_call_keeps_k_ten_and_the_budget_of_eight_thousand(
    gate_off: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    """No local engine rule runs in a service, so the class defaults decide."""
    await _recall_tool()
    assert [call["k"] for call in recall.original] == [10]
    assert injection_module.effective_injection_max_chars() == 8000
    assert effective_max_per_session() == 3


def test_the_call_arguments_of_the_tool_keep_k_unset_when_the_client_sends_none() -> None:
    assert McpRecallArgs(query="q").k is None
    assert McpRecallArgs(query="q", k=7).k == 7
    assert json.loads(McpRecallArgs(query="q").model_dump_json())["k"] is None


async def test_with_selection_off_max_chars_lowers_the_block_and_the_items(
    gate_off: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    whole = await _recall_tool()
    cut = await _recall_tool({"max_chars": 260})
    block = injection_module.build_recalled_memory_block_with_ids(_control(), max_chars=260)
    assert 0 < len(block.rendered_ids) < len(_ids(whole))
    assert _ids(cut) == block.rendered_ids
    assert len(cut["structuredContent"]["formatted"]) < len(whole["structuredContent"]["formatted"])
    assert "selection" not in cut["structuredContent"]
    assert persisted[1]["rendered_ids"] == block.rendered_ids
    assert [row["id"] for row in persisted[1]["rows"]] == block.rendered_ids
    assert [call["k"] for call in recall.original] == [10, 10]


@needs_numpy
async def test_max_chars_lowers_the_block_after_the_gate_has_chosen(
    gate_on: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    recall.query_vector = _vector(ALL_KEPT)
    whole = await _recall_tool()
    cut = await _recall_tool({"max_chars": 260})
    rows = [_row(row_id) for row_id in _ids(whole)]
    shown = injection_module.build_recalled_memory_block_with_ids(rows, max_chars=260).rendered_ids
    assert 0 < len(shown) < 6
    assert _ids(cut) == shown == _ids(whole)[: len(shown)]
    selection = _selection(cut)
    assert (selection["applied"], selection["kept"], selection["pool"]) == (True, 6, 6)
    assert persisted[1]["rendered_ids"] == shown
    assert [row["id"] for row in persisted[1]["rows"]] == shown
    assert len(recall.wide) == 2 and recall.original == []


@needs_numpy
async def test_max_chars_and_k_are_both_ceilings(
    gate_on: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    recall.query_vector = _vector(ALL_KEPT)
    shown = len(_ids(await _recall_tool({"max_chars": 260})))
    assert shown >= 2
    assert len(_ids(await _recall_tool({"max_chars": 260, "k": 1}))) == 1
    assert len(_ids(await _recall_tool({"max_chars": 260, "k": shown + 1}))) == shown


async def test_max_chars_never_raises_the_product_budget(
    gate_off: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [_row(row_id) for row_id in POOL_IDS]
    build = injection_module.build_recalled_memory_block_with_ids
    assert build(rows, max_chars=10**6) == build(rows)
    monkeypatch.setenv("MEMORY_INJECTION_MAX_CHARS", "260")
    reset_settings_caches()
    assert build(rows, max_chars=8000) == build(rows)
    assert len(build(rows).rendered_ids) < 6


@pytest.mark.parametrize("value", [199, 8001, 0, -5])
async def test_a_max_chars_outside_the_range_is_refused_at_the_boundary(
    value: int, gate_off: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "memory_recall",
            "arguments": {"query": QUESTION, "project": PROJECT, "max_chars": value},
        },
    }
    _, reply = await mcp_server.handle_payload(mcp_server.mcp_actor("u1"), "key-1", message)
    assert reply["error"]["code"] == -32602
    assert recall.original == []


def test_the_tool_schema_and_the_call_arguments_bound_max_chars() -> None:
    schema = next(t for t in mcp_admin.tool_definitions() if t["name"] == "memory_recall")[
        "inputSchema"
    ]
    assert schema["properties"]["max_chars"]["minimum"] == 200
    assert schema["properties"]["max_chars"]["maximum"] == 8000
    assert McpRecallArgs(query="q").max_chars is None
    assert McpRecallArgs(query="q", max_chars=200).max_chars == 200
    assert McpRecallArgs(query="q", max_chars=8000).max_chars == 8000


@needs_numpy
@pytest.mark.parametrize("tiers", [["episodic"], []])
async def test_a_call_with_tiers_skips_the_gate_and_says_so(
    tiers: list[str],
    gate_on: None,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recall.query_vector = _vector(TWO_KEPT)
    result = await _recall_tool({"tiers": tiers})
    assert _selection(result) == {
        "applied": False,
        "pool": 0,
        "kept": 0,
        "reason": "tiers",
        "scoreMs": 0.0,
        "packOrder": False,
    }
    assert recall.wide == []
    assert [(call["k"], call["tiers"]) for call in recall.original] == [(10, tiers)]
    assert _ids(result) == [*POOL_IDS, JOINED_ID]
    _knob(monkeypatch, "off")
    original = await _recall_tool({"tiers": tiers})
    assert "selection" not in original["structuredContent"]
    assert _structured_without_clock(result) | {"selection": None} == _structured_without_clock(
        original
    ) | {"selection": None}


async def test_a_call_with_tiers_and_no_artifact_has_no_selection_field(
    monkeypatch: pytest.MonkeyPatch,
    recall: _Recall,
    persisted: list[dict[str, Any]],
    db_engine: Any,
) -> None:
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {"0" * 64: 10})
    _knob(monkeypatch, "on")
    result = await _recall_tool({"tiers": ["episodic"]})
    assert "selection" not in result["structuredContent"]


async def test_with_selection_off_items_hold_every_recalled_row_even_when_the_block_cannot(
    gate_off: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    recall.pool_ids = list(range(1, 11))
    recall.size = 3000
    result = await _recall_tool()
    recalled = [*recall.pool_ids, JOINED_ID]
    assert _ids(result) == recalled
    assert [row["id"] for row in persisted[0]["rows"]] == recalled
    assert 0 < len(persisted[0]["rendered_ids"]) < len(recalled)
    assert persisted[0]["rendered_ids"] == recalled[: len(persisted[0]["rendered_ids"])]
    assert "selection" not in result["structuredContent"]


@needs_numpy
async def test_a_call_with_no_k_keeps_every_row_the_gate_kept_even_above_ten(
    gate_on: None, recall: _Recall, persisted: list[dict[str, Any]]
) -> None:
    recall.pool_ids = list(range(1, 21))
    recall.query_vector = _vector(25)
    result = await _recall_tool()
    kept = _selection(result)["kept"]
    assert kept > 10 and len(_ids(result)) == kept
    assert (_selection(result)["pool"], _selection(result)["applied"]) == (20, True)
    assert [row["id"] for row in persisted[0]["rows"]] == _ids(result)
    assert len(_ids(await _recall_tool({"k": 10}))) == 10
