"""The memory loop over MCP and coding-CLI hooks: turn capture, consolidation, recall, the stdio
server, the lifecycle hook commands and the hook installer."""

from __future__ import annotations

import io
import json
import sqlite3
import tomllib
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from sqlalchemy import select

from memtrunk_memory import __main__ as cli
from memtrunk_memory import hooks_cli, mcp_server
from memtrunk_memory.admin import mcp as mcp_admin
from memtrunk_memory.admin.mcp import LOCAL_REQUEST_PATH
from memtrunk_memory.shared.models import ConsolidationJob, MemoryCaptureTurn
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.settings_support import enable_auth, reset_settings_caches

SEVEN_TOOLS = [
    "memory_recall",
    "memory_remember",
    "memory_capture_turn",
    "memory_consolidate",
    "memory_entities",
    "memory_graph",
    "memory_status",
]
PROJECT = "/work/proj"


def _rpc(method: str, rpc_id: int | None = 1, **params: Any) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if rpc_id is not None:
        message["id"] = rpc_id
    return message | ({"params": params} if params else {})


def _call(name: str, arguments: dict[str, Any], rpc_id: int = 1) -> dict[str, Any]:
    return _rpc("tools/call", rpc_id, name=name, arguments=arguments)


async def _tool(name: str, arguments: dict[str, Any], user: str = "u1") -> dict[str, Any]:
    status, reply = await mcp_server.handle_payload(
        mcp_server.mcp_actor(user), "key-1", _call(name, arguments)
    )
    assert status == 200 and "result" in reply, reply
    return reply["result"]


def _turn(role: str, content: str, **extra: str) -> dict[str, str]:
    return {"role": role, "content": content, **extra}


async def _inbox(user: str = "u1") -> list[MemoryCaptureTurn]:
    async with get_memory_sessionmaker()() as session:
        rows = await session.scalars(
            select(MemoryCaptureTurn)
            .where(MemoryCaptureTurn.userId == user)
            .order_by(MemoryCaptureTurn.id)
        )
        return list(rows)


async def _jobs() -> list[ConsolidationJob]:
    async with get_memory_sessionmaker()() as session:
        return list(await session.scalars(select(ConsolidationJob)))


# ─── the tool list ──────────────────────────────────────────────────────────


def test_mcp_tools_list_includes_capture_turn_and_consolidate() -> None:
    tools = mcp_admin.tool_definitions()
    assert [tool["name"] for tool in tools] == SEVEN_TOOLS
    schemas = {tool["name"]: tool["inputSchema"] for tool in tools}
    assert schemas["memory_capture_turn"]["required"] == ["session_id", "turns"]
    assert schemas["memory_consolidate"]["required"] == ["session_id"]
    assert all(tool["description"] for tool in tools)


async def test_tools_list_over_the_protocol_serves_the_seven_tools() -> None:
    _, reply = await mcp_server.handle_payload(mcp_server.mcp_actor("u1"), None, _rpc("tools/list"))
    assert [tool["name"] for tool in reply["result"]["tools"]] == SEVEN_TOOLS


# ─── the tools, end to end ──────────────────────────────────────────────────


async def test_mcp_capture_turn_and_consolidate_end_to_end(db_engine) -> None:
    turns = [
        _turn("user", "How do I run the tests?", turn_id="t1"),
        _turn("assistant", "make test"),
    ]
    captured = await _tool(
        "memory_capture_turn", {"session_id": "s1", "project": PROJECT, "turns": turns}
    )
    assert captured["isError"] is False
    assert captured["structuredContent"] == {
        "captured": 2,
        "duplicates": 0,
        "sessionId": "s1",
        "project": PROJECT,
    }
    rows = await _inbox()
    assert [(r.role, r.content, r.sessionId, r.project) for r in rows] == [
        ("user", "How do I run the tests?", "s1", PROJECT),
        ("assistant", "make test", "s1", PROJECT),
    ]

    again = await _tool(
        "memory_capture_turn", {"session_id": "s1", "project": PROJECT, "turns": turns[:1]}
    )
    assert again["structuredContent"]["captured"] == 0
    assert again["structuredContent"]["duplicates"] == 1
    assert len(await _inbox()) == 2

    queued = await _tool("memory_consolidate", {"session_id": "s1", "project": PROJECT})
    assert queued["isError"] is False
    assert queued["structuredContent"] == {
        "sessionId": "s1",
        "project": PROJECT,
        "queued": True,
        "waited": False,
        "consolidationEnabled": False,
        "consolidatedSessions": 0,
    }
    (job,) = await _jobs()
    assert (job.userId, job.sessionId, job.status) == ("u1", "s1", "pending")


async def test_a_capture_is_scoped_to_the_calling_user(db_engine) -> None:
    await _tool("memory_capture_turn", {"session_id": "s1", "turns": [_turn("user", "mine")]})
    await _tool(
        "memory_capture_turn", {"session_id": "s1", "turns": [_turn("user", "yours")]}, user="u2"
    )
    assert [r.content for r in await _inbox("u1")] == ["mine"]
    assert [r.content for r in await _inbox("u2")] == ["yours"]


async def _consolidate_with_wait(
    monkeypatch: pytest.MonkeyPatch, *, request_path: str | None
) -> tuple[list[str], dict[str, Any], dict[str, Any]]:
    """Call ``memory_consolidate`` with wait. Return the steps that ran in order, the keyword
    arguments of the drain and the tool result."""
    steps: list[str] = []
    drain_kwargs: dict[str, Any] = {}

    async def drain(_sm: Any, **kwargs: Any) -> int:
        steps.append("drain")
        drain_kwargs.update(kwargs)
        return 0

    async def tick(_sm: Any) -> None:
        steps.append("enrichment tick")

    async def consolidation(_sm: Any) -> int:
        steps.append("consolidation")
        return 3

    monkeypatch.setattr(mcp_admin, "memory_consolidation_enabled", lambda: True)
    monkeypatch.setattr(mcp_admin, "memory_enrichment_enabled", lambda: True)
    monkeypatch.setattr(mcp_admin, "enrich_until_idle", drain)
    monkeypatch.setattr(mcp_admin, "run_memory_enrichment_tick", tick)
    monkeypatch.setattr(mcp_admin, "run_memory_consolidation_tick", consolidation)
    actor = (
        mcp_server.mcp_actor("u1")
        if request_path is None
        else mcp_server.mcp_actor("u1", request_path=request_path)
    )
    _, reply = await mcp_server.handle_payload(
        actor, "key-1", _call("memory_consolidate", {"session_id": "s1", "wait": True})
    )
    return steps, drain_kwargs, reply["result"]


async def test_the_service_runs_one_enrichment_tick_before_the_consolidation_tick(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps, drain_kwargs, result = await _consolidate_with_wait(monkeypatch, request_path=None)
    assert steps == ["enrichment tick", "consolidation"]
    assert drain_kwargs == {}
    assert result["structuredContent"]["consolidatedSessions"] == 3
    assert (
        "the enrichment step and one consolidation tick ran (3 session(s))"
        in result["content"][0]["text"]
    )

    await _tool("memory_consolidate", {"session_id": "s1"})
    assert steps == ["enrichment tick", "consolidation"]


async def test_the_local_engine_drains_the_inbox_within_a_batch_and_time_bound(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps, drain_kwargs, result = await _consolidate_with_wait(
        monkeypatch, request_path=LOCAL_REQUEST_PATH
    )
    assert steps == ["drain", "consolidation"]
    assert drain_kwargs == {
        "max_batches": mcp_admin._LOCAL_WAIT_ENRICH_MAX_BATCHES,
        "max_seconds": mcp_admin._LOCAL_WAIT_ENRICH_MAX_SECONDS,
    }
    assert result["structuredContent"]["waited"] is True


async def test_consolidate_with_wait_does_no_work_while_consolidation_is_disabled(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def forbidden(_sm: Any) -> int:
        raise AssertionError("a disabled consolidation must not tick")

    monkeypatch.setattr(mcp_admin, "run_memory_consolidation_tick", forbidden)
    result = await _tool("memory_consolidate", {"session_id": "s1", "wait": True})
    assert result["isError"] is False
    assert result["structuredContent"]["waited"] is False
    assert "disabled" in result["content"][0]["text"]
    assert len(await _jobs()) == 1


async def test_capture_turn_without_consent_is_a_tool_error_not_a_protocol_error(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_auth(monkeypatch)
    result = await _tool("memory_capture_turn", {"session_id": "s1", "turns": [_turn("user", "x")]})
    assert result["isError"] is True
    assert "capture is not enabled" in result["content"][0]["text"]
    assert await _inbox() == []


async def test_capture_turn_validates_its_arguments(db_engine) -> None:
    for arguments in (
        {"session_id": "s1", "turns": []},
        {"session_id": "", "turns": [_turn("user", "x")]},
        {"session_id": "s1", "turns": [_turn("system", "x")]},
        {"turns": [_turn("user", "x")]},
    ):
        _, reply = await mcp_server.handle_payload(
            mcp_server.mcp_actor("u1"), None, _call("memory_capture_turn", arguments)
        )
        assert reply["error"]["code"] == -32602, arguments


async def test_a_remembered_memory_is_recalled_through_the_tools(db_engine) -> None:
    stored = await _tool(
        "memory_remember", {"content": "Deploys run from the Makefile.", "project": PROJECT}
    )
    assert stored["isError"] is False
    recalled = await _tool("memory_recall", {"query": "how do deploys run", "project": PROJECT})
    assert recalled["isError"] is False
    assert "Makefile" in recalled["content"][0]["text"]


# ─── the stdio loop ─────────────────────────────────────────────────────────


async def _stdio(lines: list[str], send: hooks_cli.Transport) -> list[dict[str, Any]]:
    stdout = io.StringIO()
    await hooks_cli.run_mcp_stdio(send, io.StringIO("\n".join(lines) + "\n"), stdout)
    return [json.loads(line) for line in stdout.getvalue().splitlines()]


async def test_mcp_stdio_loop_handles_initialize_and_tool_calls(db_engine) -> None:
    replies = await _stdio(
        [
            json.dumps(_rpc("initialize", 1, protocolVersion="2025-03-26")),
            json.dumps(_rpc("notifications/initialized", None)),
            "",
            json.dumps(_rpc("tools/list", 2)),
            json.dumps(_call("memory_remember", {"content": "Tabs over spaces."}, 3)),
            json.dumps(
                _call(
                    "memory_capture_turn",
                    {"session_id": "s1", "turns": [_turn("user", "hello there")]},
                    4,
                )
            ),
            json.dumps(_call("memory_consolidate", {"session_id": "s1"}, 5)),
            json.dumps(_call("memory_recall", {"query": "tabs or spaces"}, 6)),
            "{not json",
        ],
        hooks_cli.local_transport("stdio-user"),
    )
    by_id = {reply["id"]: reply for reply in replies}
    assert [reply["id"] for reply in replies] == [1, 2, 3, 4, 5, 6, None]
    assert by_id[1]["result"]["serverInfo"]["name"] == "memtrunk-memory"
    assert [t["name"] for t in by_id[2]["result"]["tools"]] == SEVEN_TOOLS
    assert by_id[3]["result"]["isError"] is False
    assert by_id[4]["result"]["structuredContent"]["captured"] == 1
    assert by_id[5]["result"]["structuredContent"]["queued"] is True
    assert "Tabs over spaces" in by_id[6]["result"]["content"][0]["text"]
    assert by_id[None]["error"]["code"] == mcp_server.PARSE_ERROR
    assert [r.content for r in await _inbox("stdio-user")] == ["hello there"]


async def test_stdio_batches_and_notification_only_batches(db_engine) -> None:
    replies = await _stdio(
        [
            json.dumps([_rpc("ping", 1), _rpc("notifications/x", None)]),
            json.dumps([_rpc("notifications/x", None)]),
        ],
        hooks_cli.local_transport("u1"),
    )
    assert replies == [[{"jsonrpc": "2.0", "id": 1, "result": {}}]]


@respx.mock
async def test_stdio_forwards_to_a_service_over_http_with_the_bearer_key() -> None:
    route = respx.post("http://memory.test/mcp").mock(
        side_effect=lambda request: (
            httpx.Response(202)
            if "id" not in json.loads(request.content)
            else httpx.Response(200, json={"jsonrpc": "2.0", "id": 7, "result": {}})
        )
    )
    async with httpx.AsyncClient() as client:
        send = hooks_cli.http_transport(client, "http://memory.test/", "mk_secret")
        replies = await _stdio(
            [json.dumps(_rpc("notifications/initialized", None)), json.dumps(_rpc("ping", 7))],
            send,
        )
    assert replies == [{"jsonrpc": "2.0", "id": 7, "result": {}}]
    assert all(call.request.headers["Authorization"] == "Bearer mk_secret" for call in route.calls)
    assert route.call_count == 2


@respx.mock
async def test_a_failing_service_is_a_json_rpc_error_for_a_request_and_silence_for_a_notice() -> (
    None
):
    respx.post("http://memory.test/mcp").mock(return_value=httpx.Response(401))
    async with httpx.AsyncClient() as client:
        send = hooks_cli.http_transport(client, "http://memory.test", None)
        replies = await _stdio(
            [json.dumps(_rpc("notifications/initialized", None)), json.dumps(_rpc("ping", 9))],
            send,
        )
    assert [r["id"] for r in replies] == [9]
    assert replies[0]["error"]["code"] == mcp_server.INTERNAL_ERROR
    assert "401" in replies[0]["error"]["message"]


# ─── the commands ───────────────────────────────────────────────────────────


def _run(*argv: str) -> int:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(list(argv))
    code = exit_info.value.code
    return 0 if code is None else int(code)


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    file = tmp_path / "memory.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
    monkeypatch.delenv("MEMTRUNK_MEMORY_URL", raising=False)
    monkeypatch.delenv("MEMTRUNK_MEMORY_KEY", raising=False)
    monkeypatch.delenv("MEMTRUNK_USER_ID", raising=False)
    reset_settings_caches()
    return file


def _stdin(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(text))


def _rows(database: Path, sql: str) -> list[tuple[Any, ...]]:
    with sqlite3.connect(database) as connection:
        return connection.execute(sql).fetchall()


def _inbox_rows(database: Path) -> list[tuple[Any, ...]]:
    return _rows(
        database,
        "SELECT userId, sessionId, project, role, content FROM memory_capture_turn ORDER BY id",
    )


def test_mcp_command_serves_stdio_from_the_local_engine(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    requests = [
        _rpc("initialize", 1),
        _rpc("notifications/initialized", None),
        _call("memory_capture_turn", {"session_id": "s1", "turns": [_turn("user", "hi")]}, 2),
    ]
    _stdin(monkeypatch, "\n".join(json.dumps(r) for r in requests) + "\n")
    assert _run("mcp", "--user-id", "alice") == 0
    out = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["id"] for r in out] == [1, 2]
    assert out[1]["result"]["structuredContent"]["captured"] == 1
    assert _inbox_rows(database) == [("alice", "s1", None, "user", "hi")]


@respx.mock
def test_mcp_command_forwards_to_a_service_url(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    route = respx.post("http://memory.test/mcp").mock(
        return_value=httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {}})
    )
    monkeypatch.setenv("MEMTRUNK_MEMORY_KEY", "mk_env")
    _stdin(monkeypatch, json.dumps(_rpc("ping", 1)) + "\n")
    assert _run("mcp", "--url", "http://memory.test") == 0
    assert json.loads(capsys.readouterr().out) == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert route.calls.last.request.headers["Authorization"] == "Bearer mk_env"
    assert not database.exists()


def test_mcp_http_serves_the_service_on_the_given_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served: list[tuple[str | None, int | None]] = []
    monkeypatch.setattr(cli, "_serve", lambda host=None, port=None: served.append((host, port)))
    cli.main(["mcp", "--http", "--host", "127.0.0.1", "--port", "9100"])
    assert served == [("127.0.0.1", 9100)]


def test_hook_capture_turn_stores_the_prompt_and_response_from_stdin(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    event = {
        "session_id": "s1",
        "cwd": PROJECT,
        "hook_event_name": "AfterAgent",
        "prompt": "Add a health check",
        "prompt_response": "Added /healthz.",
    }
    _stdin(monkeypatch, json.dumps(event))
    assert _run("hook", "capture-turn") == 0
    assert _inbox_rows(database) == [
        ("local-user", "s1", PROJECT, "user", "Add a health check"),
        ("local-user", "s1", PROJECT, "assistant", "Added /healthz."),
    ]


def test_hook_capture_turn_reads_the_latest_exchange_from_a_transcript(
    database: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def entry(role: str, content: Any, uuid: str, **extra: Any) -> str:
        return json.dumps(
            {"type": role, "uuid": uuid, "message": {"role": role, "content": content}} | extra
        )

    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        "\n".join(
            [
                entry("user", "first question", "u-1"),
                entry("assistant", [{"type": "text", "text": "first answer"}], "a-1"),
                entry("user", [{"type": "text", "text": "Refactor the loader"}], "u-2"),
                entry("assistant", [{"type": "tool_use", "name": "Read", "input": {}}], "a-2"),
                entry("user", [{"type": "tool_result", "content": "file body"}], "u-3"),
                entry("assistant", [{"type": "text", "text": "Loader refactored."}], "a-3"),
                entry(
                    "assistant", [{"type": "text", "text": "sidechain"}], "a-4", isSidechain=True
                ),
                "not json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    event = json.dumps({"session_id": "s2", "cwd": PROJECT, "transcript_path": str(transcript)})
    for _ in range(2):
        _stdin(monkeypatch, event)
        assert _run("hook", "capture-turn") == 0
    assert _inbox_rows(database) == [
        ("local-user", "s2", PROJECT, "user", "Refactor the loader"),
        ("local-user", "s2", PROJECT, "assistant", "Loader refactored."),
    ]


def test_hook_capture_turn_takes_explicit_flags_and_a_codex_notify_argument(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stdin(monkeypatch, "")
    flags = ("--session-id", "s3", "--project", PROJECT, "--role", "assistant")
    assert _run("hook", "capture-turn", *flags, "--content", "Use uv.") == 0
    notify = json.dumps(
        {
            "type": "agent-turn-complete",
            "thread-id": "th-1",
            "turn-id": "tu-1",
            "cwd": "/work/codex",
            "input-messages": ["older", "run the linter"],
            "last-assistant-message": "Linter is clean.",
        }
    )
    assert _run("hook", "capture-turn", notify) == 0
    assert _inbox_rows(database) == [
        ("local-user", "s3", PROJECT, "assistant", "Use uv."),
        ("local-user", "th-1", "/work/codex", "user", "run the linter"),
        ("local-user", "th-1", "/work/codex", "assistant", "Linter is clean."),
    ]


def test_hook_without_a_session_id_derives_a_stable_one_per_project(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for prompt in ("one", "two"):
        _stdin(monkeypatch, json.dumps({"cwd": PROJECT, "prompt": prompt}))
        assert _run("hook", "capture-turn") == 0
    sessions = {row[1] for row in _inbox_rows(database)}
    assert len(sessions) == 1 and next(iter(sessions)).startswith("hook-")


def test_hook_consolidate_queues_the_session(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stdin(monkeypatch, json.dumps({"session_id": "s1", "cwd": PROJECT}))
    assert _run("hook", "consolidate") == 0
    assert _rows(database, "SELECT userId, sessionId, status FROM consolidation_job") == [
        ("local-user", "s1", "pending")
    ]


def test_hook_recall_prints_the_remembered_context_as_hook_output(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    remember = _call(
        "memory_remember", {"content": "The release branch is develop.", "project": PROJECT}
    )
    _stdin(monkeypatch, json.dumps(remember) + "\n")
    assert _run("mcp") == 0
    capsys.readouterr()

    event = {
        "cwd": PROJECT,
        "hook_event_name": "UserPromptSubmit",
        "prompt": "which release branch",
    }
    _stdin(monkeypatch, json.dumps(event))
    assert _run("hook", "recall") == 0
    output = json.loads(capsys.readouterr().out)
    assert "release branch is develop" in output["additionalContext"]
    assert output["hookSpecificOutput"] == {
        "hookEventName": "UserPromptSubmit",
        "additionalContext": output["additionalContext"],
    }

    _stdin(monkeypatch, "")
    assert (
        _run("hook", "recall", "--query", "which release branch", "--project", PROJECT, "--raw")
        == 0
    )
    assert "release branch is develop" in capsys.readouterr().out


@respx.mock
def test_a_failing_hook_exits_zero_and_says_why_on_stderr(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    respx.post("http://memory.test/mcp").mock(return_value=httpx.Response(500))
    for hook in ("capture-turn", "consolidate", "recall"):
        _stdin(monkeypatch, json.dumps({"session_id": "s1", "prompt": "secret prompt text"}))
        assert _run("hook", hook, "--url", "http://memory.test") == 0
        captured = capsys.readouterr()
        assert captured.out == ""
        assert f"memtrunk hook {hook}" in captured.err and "500" in captured.err
        assert "secret prompt text" not in captured.err


def test_a_refused_capture_is_reported_on_stderr_with_exit_zero(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true")
    reset_settings_caches()
    _stdin(monkeypatch, json.dumps({"session_id": "s1", "prompt": "hello"}))
    assert _run("hook", "capture-turn") == 0
    assert "capture is not enabled" in capsys.readouterr().err
    assert _inbox_rows(database) == []


# ─── the installer ──────────────────────────────────────────────────────────

_DATA_DIR = "/srv/memtrunk-data"
_MCP_ARGS = ["mcp", "--data-dir", _DATA_DIR]
_HOOK_COMMANDS = {
    "recall": f"memtrunk hook recall --data-dir {_DATA_DIR}",
    "capture": f"memtrunk hook capture-turn --data-dir {_DATA_DIR}",
    "consolidate": f"memtrunk hook consolidate --data-dir {_DATA_DIR}",
}


def _commands(settings: dict[str, Any], event: str) -> list[str]:
    return [h["command"] for group in settings["hooks"][event] for h in group["hooks"]]


def _install(*extra: str, client: str, target: Path) -> int:
    return _run(
        "hooks",
        "install",
        "--client",
        client,
        "--target-dir",
        str(target),
        "--data-dir",
        _DATA_DIR,
        "--no-model-download",
        *extra,
    )


def test_cli_hooks_install_claude_code_merges_into_existing_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / ".claude" / "settings.json"
    path.parent.mkdir()
    existing = {
        "theme": "dark",
        "mcpServers": {"other": {"command": "other-mcp"}},
        "hooks": {"Stop": [{"hooks": [{"type": "command", "command": "echo done"}]}]},
    }
    path.write_text(json.dumps(existing), encoding="utf-8")

    assert _install("--dry-run", client="claude-code", target=tmp_path) == 0
    assert json.loads(path.read_text(encoding="utf-8")) == existing
    printed, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out)
    assert "memtrunk" not in printed["mcpServers"]

    assert _install(client="claude-code", target=tmp_path) == 0
    settings = json.loads(path.read_text(encoding="utf-8"))
    assert settings["theme"] == "dark"
    assert settings["mcpServers"] == {"other": {"command": "other-mcp"}}
    project_servers = json.loads((tmp_path / ".mcp.json").read_text(encoding="utf-8"))
    assert project_servers["mcpServers"]["memtrunk"] == {"command": "memtrunk", "args": _MCP_ARGS}
    assert _commands(settings, "UserPromptSubmit") == [_HOOK_COMMANDS["recall"]]
    assert _commands(settings, "Stop") == [
        "echo done",
        _HOOK_COMMANDS["capture"],
        _HOOK_COMMANDS["consolidate"],
    ]

    written = path.read_text(encoding="utf-8")
    assert _install(client="claude-code", target=tmp_path) == 0
    assert path.read_text(encoding="utf-8") == written


def test_cli_hooks_install_cursor_wires_the_mcp_server_only(tmp_path: Path) -> None:
    path = tmp_path / ".cursor" / "mcp.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"mcpServers": {"other": {"url": "http://x"}}}), encoding="utf-8")
    assert _install(client="cursor", target=tmp_path) == 0
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "mcpServers": {
            "other": {"url": "http://x"},
            "memtrunk": {"command": "memtrunk", "args": _MCP_ARGS},
        }
    }


def test_cli_hooks_install_gemini_merges_mcp_and_agent_hooks(tmp_path: Path) -> None:
    assert _install("--command", "/opt/bin/memtrunk", client="gemini", target=tmp_path) == 0
    settings = json.loads((tmp_path / ".gemini" / "settings.json").read_text(encoding="utf-8"))
    assert settings["mcpServers"]["memtrunk"] == {
        "command": "/opt/bin/memtrunk",
        "args": _MCP_ARGS,
    }
    assert _commands(settings, "BeforeAgent") == [
        f"/opt/bin/memtrunk hook recall --data-dir {_DATA_DIR}"
    ]
    assert _commands(settings, "AfterAgent") == [
        f"/opt/bin/memtrunk hook capture-turn --data-dir {_DATA_DIR}",
        f"/opt/bin/memtrunk hook consolidate --data-dir {_DATA_DIR}",
    ]
    assert all(group["matcher"] == "*" for group in settings["hooks"]["AfterAgent"])


def test_cli_hooks_install_codex_adds_the_mcp_table_and_notify_to_toml(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / ".codex" / "config.toml"
    path.parent.mkdir()
    path.write_text('model = "gpt-5"\n\n[mcp_servers.other]\ncommand = "x"\n', encoding="utf-8")

    assert _install("--print", client="codex", target=tmp_path) == 0
    assert tomllib.loads(capsys.readouterr().out)["mcp_servers"]["memtrunk"]["args"] == _MCP_ARGS
    assert "memtrunk" not in path.read_text(encoding="utf-8")

    assert _install(client="codex", target=tmp_path) == 0
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    assert config["model"] == "gpt-5"
    assert config["mcp_servers"]["other"] == {"command": "x"}
    assert config["mcp_servers"]["memtrunk"] == {"command": "memtrunk", "args": _MCP_ARGS}
    assert config["notify"] == ["memtrunk", "hook", "capture-turn", "--data-dir", _DATA_DIR]

    written = path.read_text(encoding="utf-8")
    assert _install(client="codex", target=tmp_path) == 0
    assert path.read_text(encoding="utf-8") == written


def test_cli_hooks_install_codex_never_replaces_the_users_own_notify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / ".codex" / "config.toml"
    path.parent.mkdir()
    path.write_text('notify = ["notify-send", "Codex"]\n', encoding="utf-8")
    assert _install(client="codex", target=tmp_path) == 0
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    assert config["notify"] == ["notify-send", "Codex"]
    assert "memtrunk" in config["mcp_servers"]
    assert "notify is already set" in capsys.readouterr().err


@pytest.mark.parametrize("client", ["claude-code", "cursor", "codex", "gemini"])
def test_cli_hooks_install_creates_the_config_in_a_fresh_directory(
    client: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _install("--dry-run", client=client, target=tmp_path) == 0
    assert not any(tmp_path.iterdir())
    assert "memtrunk" in capsys.readouterr().out
    assert _install(client=client, target=tmp_path) == 0
    written = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert len(written) == (2 if client == "claude-code" else 1)
    assert all("memtrunk" in p.read_text(encoding="utf-8") for p in written)


@pytest.mark.parametrize(
    ("client", "name"), [("claude-code", "settings.json"), ("codex", "config.toml")]
)
def test_cli_hooks_install_refuses_to_overwrite_an_unparseable_config(
    client: str, name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / {"claude-code": ".claude", "codex": ".codex"}[client] / name
    path.parent.mkdir()
    path.write_text("{ broken = [", encoding="utf-8")
    assert _install(client=client, target=tmp_path) == 1
    assert path.read_text(encoding="utf-8") == "{ broken = ["
    assert "was not changed" in capsys.readouterr().err


def test_cli_hooks_install_user_scope_uses_the_home_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert (
        _run("hooks", "install", "--client", "cursor", "--scope", "user", "--no-model-download")
        == 0
    )
    assert (tmp_path / ".cursor" / "mcp.json").is_file()
