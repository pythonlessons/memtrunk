"""One memory source per agent session. A hook that runs with ``--url`` does nothing when the agent
already sends its model requests through the same service, because the gateway then handles memory.
The guard compares the origin only, and its output never shows any part of the base URL value."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory import __main__ as cli
from memtrunk_memory import hooks_cli
from tests.settings_support import reset_settings_caches
from tests.test_hooks_install_remote import (
    _CLIENT_FILES,
    KEY,
    KEY_VARIABLE,
    RECALLED,
    URL,
    _remote,
    _Stub,
)

VARIABLES = (
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_BEDROCK_BASE_URL",
    "ANTHROPIC_BEDROCK_MANTLE_BASE_URL",
    "ANTHROPIC_VERTEX_BASE_URL",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "ANTHROPIC_AWS_BASE_URL",
    "ANTHROPIC_GOOGLE_CLOUD_BASE_URL",
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_VERTEX_BASE_URL",
    "OPENAI_BASE_URL",
)
HOOKS = ("recall", "capture-turn", "consolidate")
TOKEN = "tok-9f3a7c1d-never-print-me"
EVENT = {
    "session_id": "s1",
    "cwd": "/work/app",
    "hook_event_name": "UserPromptSubmit",
    "prompt": "which release branch",
    "prompt_response": "It is develop.",
}


def skipped_line(hook: str, variable: str) -> str:
    return (
        f"memtrunk hook {hook}: skipped. The agent already sends its requests through this "
        "service, so the gateway handles memory for this session. "
        f"Change {variable} or remove the hooks to choose one path."
    )


def install_note(variable: str) -> str:
    return (
        f"hooks install: {variable} already sends this agent's requests through this service, "
        "so the hooks will skip and the gateway handles memory. "
        f"Remove {variable} or the hooks to choose one path."
    )


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in (*VARIABLES, KEY_VARIABLE, "MEMTRUNK_MEMORY_URL", "MEMTRUNK_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    reset_settings_caches()


@pytest.fixture
def stub() -> Iterator[_Stub]:
    service = _Stub()
    service.thread.start()
    yield service
    service.server.shutdown()
    service.server.server_close()


def run(*argv: str) -> int:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(list(argv))
    code = exit_info.value.code
    return 0 if code is None else int(code)


def hook(monkeypatch: pytest.MonkeyPatch, name: str, url: str, event: dict[str, Any]) -> int:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
    return run("hook", name, "--url", url)


MATCHES = [
    ("https://h.example.test", "https://h.example.test", True),
    ("https://h.example.test", "https://h.example.test:443", True),
    ("https://h.example.test:443", "https://h.example.test", True),
    ("http://h.example.test", "http://h.example.test:80", True),
    ("http://h.example.test:80", "http://h.example.test", True),
    ("https://h.example.test", "HTTPS://H.Example.TEST", True),
    ("https://h.example.test", "https://h.example.test.", True),
    ("https://h.example.test.", "https://h.example.test", True),
    ("https://h.example.test", f"https://h.example.test/{TOKEN}", True),
    ("https://h.example.test/memory", f"https://h.example.test/{TOKEN}/v1", True),
    ("https://h.example.test", f"https://user:{TOKEN}@h.example.test", True),
    ("https://h.example.test", f"https://h.example.test/?key={TOKEN}", True),
    ("https://h.example.test", f"https://h.example.test/#{TOKEN}", True),
    ("http://127.0.0.1:8080", "http://127.0.0.1:8080/p", True),
    ("http://[::1]:8080", "http://[::1]:8080/p", True),
    ("http://[::1]:8080", "http://[::2]:8080", False),
    ("https://h.example.test", "https://other.example.test", False),
    ("https://h.example.test", "https://www.h.example.test", False),
    ("https://h.example.test", "https://h.example.test:8443", False),
    ("https://h.example.test:8443", "https://h.example.test", False),
    ("https://h.example.test:8443", "http://h.example.test:8443", False),
    ("https://h.example.test", "http://h.example.test", False),
    ("http://h.example.test", "https://h.example.test", False),
    ("https://h.example.test", "https://h.example.test:80", False),
    ("https://h.example.test", "ftp://h.example.test", False),
    ("https://h.example.test", "h.example.test", False),
    ("https://h.example.test", "https:///no-host", False),
    ("https://h.example.test", "https://[::1", False),
    ("https://h.example.test", "https://h.example.test:port", False),
    ("https://h.example.test", "https://h.example.test:99999", False),
    ("https://h.example.test", "not a url", False),
    ("https://h.example.test", "", False),
]


@pytest.mark.parametrize(("service", "value", "matches"), MATCHES)
def test_the_origin_rule(service: str, value: str, matches: bool) -> None:
    found = hooks_cli.agent_routes_through(service, {"ANTHROPIC_BASE_URL": value})
    assert found == ("ANTHROPIC_BASE_URL" if matches else None)


def test_the_variable_list_is_the_documented_one() -> None:
    assert hooks_cli.AGENT_BASE_URL_VARIABLES == VARIABLES


def test_the_rule_names_the_first_matching_variable_and_ignores_the_others() -> None:
    environ = {
        "GOOGLE_VERTEX_BASE_URL": URL,
        "ANTHROPIC_VERTEX_BASE_URL": URL,
        "ANTHROPIC_BASE_URL": "https://other.example.test",
        "UNRELATED_BASE_URL": URL,
    }
    assert hooks_cli.agent_routes_through(URL, environ) == "ANTHROPIC_VERTEX_BASE_URL"
    assert hooks_cli.agent_routes_through(URL, {"UNRELATED_BASE_URL": URL}) is None
    assert hooks_cli.agent_routes_through(URL, {}) is None
    assert hooks_cli.agent_routes_through("", {"ANTHROPIC_BASE_URL": URL}) is None


@pytest.mark.parametrize("name", HOOKS)
@pytest.mark.parametrize("variable", VARIABLES)
def test_a_hook_does_nothing_when_the_agent_base_url_is_the_service(
    variable: str,
    name: str,
    stub: _Stub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    monkeypatch.setenv(variable, f"{stub.url}/{TOKEN}?key={TOKEN}")
    assert hook(monkeypatch, name, stub.url, EVENT) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == skipped_line(name, variable) + "\n"
    assert stub.requests == []


def test_the_line_never_shows_the_value_the_path_the_token_or_the_key(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"{stub.url}/{TOKEN}?key={TOKEN}#{TOKEN}")
    assert hook(monkeypatch, "recall", stub.url, EVENT) == 0
    captured = capsys.readouterr()
    shown = captured.out + captured.err
    for secret in (TOKEN, KEY, "127.0.0.1", str(stub.server.server_port), "http"):
        assert secret not in shown


def test_the_line_names_the_first_matching_variable(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", stub.url)
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", stub.url)
    assert hook(monkeypatch, "capture-turn", stub.url, EVENT) == 0
    assert (
        capsys.readouterr().err == skipped_line("capture-turn", "ANTHROPIC_FOUNDRY_BASE_URL") + "\n"
    )
    assert stub.requests == []


def test_the_service_url_from_the_environment_is_guarded_too(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MEMTRUNK_MEMORY_URL", stub.url)
    monkeypatch.setenv("OPENAI_BASE_URL", stub.url)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(EVENT)))
    assert run("hook", "recall") == 0
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", skipped_line("recall", "OPENAI_BASE_URL") + "\n")
    assert stub.requests == []


@pytest.mark.parametrize(
    "value",
    [
        "https://other.example.test",
        "http://127.0.0.1:1",
        "not a url",
        "",
        "https://[::1",
        "ftp://127.0.0.1",
    ],
)
def test_a_hook_works_when_no_base_url_names_the_service(
    value: str,
    stub: _Stub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    for variable in VARIABLES:
        monkeypatch.setenv(variable, value)
    assert hook(monkeypatch, "recall", stub.url, EVENT) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["additionalContext"] == RECALLED
    assert "skipped" not in captured.err
    assert [r["rpc"]["params"]["name"] for r in stub.requests] == ["memory_recall"]


@pytest.mark.parametrize("name", HOOKS)
def test_a_hook_works_when_no_base_url_variable_is_set(
    name: str, stub: _Stub, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    assert hook(monkeypatch, name, stub.url, EVENT) == 0
    assert "skipped" not in capsys.readouterr().err
    assert len(stub.requests) == 1


class _Unreadable(io.StringIO):
    def read(self, size: int | None = -1) -> str:
        raise AssertionError("the hook read stdin")


def test_the_skip_drains_stdin_to_the_end(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", stub.url)
    stdin = io.StringIO(json.dumps(EVENT))
    monkeypatch.setattr("sys.stdin", stdin)
    assert run("hook", "recall", "--url", stub.url) == 0
    assert stdin.read() == ""
    assert stdin.tell() == len(json.dumps(EVENT))


def test_a_stdin_that_fails_still_ends_with_exit_0(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Broken(io.StringIO):
        def read(self, size: int | None = -1) -> str:
            raise OSError("broken pipe")

    monkeypatch.setenv("ANTHROPIC_BASE_URL", stub.url)
    monkeypatch.setattr("sys.stdin", Broken())
    assert run("hook", "recall", "--url", stub.url) == 0
    assert capsys.readouterr().err == skipped_line("recall", "ANTHROPIC_BASE_URL") + "\n"


def test_the_skip_does_not_read_stdin_when_the_event_is_the_argument(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", stub.url)
    monkeypatch.setattr("sys.stdin", _Unreadable())
    assert run("hook", "capture-turn", "--url", stub.url, json.dumps(EVENT)) == 0
    assert capsys.readouterr().err == skipped_line("capture-turn", "ANTHROPIC_BASE_URL") + "\n"
    assert stub.requests == []


def test_a_real_pipe_with_a_large_event_never_breaks(stub: _Stub) -> None:
    memory_dir = Path(__file__).resolve().parents[1]
    environ = {**os.environ, "ANTHROPIC_BASE_URL": stub.url, "HOME": str(memory_dir / ".nohome")}
    environ.pop(KEY_VARIABLE, None)
    payload = json.dumps({**EVENT, "prompt": "x" * 2_000_000}).encode()
    command = [sys.executable, "-m", "memtrunk_memory", "hook", "recall", "--url", stub.url]
    with subprocess.Popen(
        command,
        cwd=memory_dir,
        env=environ,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process:
        assert process.stdin is not None
        process.stdin.write(payload)
        process.stdin.close()
        out, err = process.stdout.read(), process.stderr.read()  # type: ignore[union-attr]
        assert process.wait(timeout=60) == 0
    assert out == b""
    assert err.decode() == skipped_line("recall", "ANTHROPIC_BASE_URL") + "\n"
    assert stub.requests == []


def test_the_local_hook_ignores_the_base_url_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'memory.db'}")
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
    for variable in VARIABLES:
        monkeypatch.setenv(variable, URL)
    reset_settings_caches()
    remember = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "memory_remember",
            "arguments": {"content": "The release branch is develop.", "project": "/work/proj"},
        },
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(remember) + "\n"))
    assert run("mcp") == 0
    capsys.readouterr()
    event = {"cwd": "/work/proj", "hook_event_name": "UserPromptSubmit", "prompt": "release branch"}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
    assert run("hook", "recall") == 0
    captured = capsys.readouterr()
    assert "release branch is develop" in json.loads(captured.out)["additionalContext"]
    assert "skipped" not in captured.err


def test_the_mcp_server_still_forwards_when_the_base_url_names_the_service(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", stub.url)
    call = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {"name": "memory_recall", "arguments": {"query": "q", "project": "/p"}},
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(call) + "\n"))
    assert run("mcp", "--url", stub.url) == 0
    reply = json.loads(capsys.readouterr().out)
    assert reply["result"]["structuredContent"] == {"formatted": RECALLED}
    assert len(stub.requests) == 1


@pytest.mark.parametrize("client", list(_CLIENT_FILES))
@pytest.mark.parametrize(
    "variable", ["ANTHROPIC_BASE_URL", "GOOGLE_GEMINI_BASE_URL", "OPENAI_BASE_URL"]
)
def test_the_install_note_shows_for_every_client_and_never_stops_the_install(
    client: str,
    variable: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(variable, f"{URL}/{TOKEN}?key={TOKEN}")
    assert _remote(client, tmp_path) == 0
    err = capsys.readouterr().err
    assert install_note(variable) in err.splitlines()
    assert TOKEN not in err
    assert all((tmp_path / name).exists() for name in _CLIENT_FILES[client])


def test_the_install_note_names_the_first_matching_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GOOGLE_VERTEX_BASE_URL", URL)
    monkeypatch.setenv("ANTHROPIC_AWS_BASE_URL", URL)
    assert _remote("codex", tmp_path) == 0
    err = capsys.readouterr().err
    assert install_note("ANTHROPIC_AWS_BASE_URL") in err
    assert "GOOGLE_VERTEX_BASE_URL" not in err


@pytest.mark.parametrize("value", ["https://other.example.test", "http://memory.example.test", ""])
def test_the_install_note_stays_quiet_without_a_match(
    value: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", value)
    assert _remote("claude-code", tmp_path) == 0
    assert "already sends this agent's requests" not in capsys.readouterr().err


def test_the_install_note_stays_quiet_in_local_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", URL)
    monkeypatch.setattr(hooks_cli, "_fetch_model_for_install", lambda executable: None)
    code = run("hooks", "install", "--client", "claude-code", "--target-dir", str(tmp_path))
    assert code == 0
    assert "already sends this agent's requests" not in capsys.readouterr().err
