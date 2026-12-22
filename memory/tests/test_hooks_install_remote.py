"""``memtrunk hooks install --url`` writes remote mode: every hook and MCP entry calls the memory
service, and the key stays in the environment. The hooks run against a loopback stub service."""

from __future__ import annotations

import io
import json
import tomllib
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import pytest

from memtrunk_memory import __main__ as cli
from memtrunk_memory import hooks_cli
from memtrunk_memory.injection.injection import inject_memory
from tests.settings_support import reset_settings_caches

URL = "https://memory.example.test"
OTHER_URL = "https://other.example.test/memory"
KEY = "test-key-123"
KEY_VARIABLE = "MEMTRUNK_MEMORY_KEY"
CLAUDE = ".claude/settings.json"
CLAUDE_SERVERS = ".mcp.json"
CODEX = ".codex/config.toml"
GEMINI = ".gemini/settings.json"
CURSOR = ".cursor/mcp.json"
_CLIENT_FILES = {
    "claude-code": (CLAUDE, CLAUDE_SERVERS),
    "codex": (CODEX,),
    "gemini": (GEMINI,),
    "cursor": (CURSOR,),
}
_ENV_NAMES = (
    "MEMORY_EMBEDDING_PROVIDER",
    "MEMORY_EMBEDDER_URL",
    "MEMORY_DATABASE_URL",
    "MEMTRUNK_CONFIG_DIR",
    "MEMTRUNK_MEMORY_URL",
    KEY_VARIABLE,
    *hooks_cli.AGENT_BASE_URL_VARIABLES,
)
RECALLED = "<recalled_memory>\n- The release branch is develop.\n</recalled_memory>"


class _Fetch:
    """Stands in for ``_fetch_model_for_install``: it counts the calls and downloads nothing."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, executable: str) -> None:
        self.calls.append(executable)


@pytest.fixture(autouse=True)
def fetch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Fetch:
    """A home directory with no memtrunk settings and no model download."""
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    reset_settings_caches()
    recorder = _Fetch()
    monkeypatch.setattr(hooks_cli, "_fetch_model_for_install", recorder)
    return recorder


def _run(*argv: str) -> int:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(list(argv))
    code = exit_info.value.code
    return 0 if code is None else int(code)


def _install(client: str, target: Path, *extra: str) -> int:
    return _run("hooks", "install", "--client", client, "--target-dir", str(target), *extra)


def _remote(client: str, target: Path, *extra: str, url: str = URL) -> int:
    return _install(client, target, "--url", url, *extra)


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _commands(settings: dict[str, Any], event: str) -> list[str]:
    return [
        hook["command"] for entry in settings["hooks"].get(event, []) for hook in entry["hooks"]
    ]


def _files(target: Path, client: str) -> dict[str, str]:
    return {name: (target / name).read_text() for name in _CLIENT_FILES[client]}


def test_claude_code_project_scope_writes_the_hooks_and_the_server_with_the_url(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _remote("claude-code", tmp_path) == 0
    settings = _json(tmp_path / CLAUDE)
    assert _commands(settings, "UserPromptSubmit") == [f"memtrunk hook recall --url {URL}"]
    assert _commands(settings, "Stop") == [
        f"memtrunk hook capture-turn --url {URL}",
        f"memtrunk hook consolidate --url {URL}",
    ]
    consolidate = settings["hooks"]["Stop"][1]["hooks"][0]
    assert (consolidate["timeout"], consolidate["async"]) == (60, True)
    assert _json(tmp_path / CLAUDE_SERVERS) == {
        "mcpServers": {"memtrunk": {"command": "memtrunk", "args": ["mcp", "--url", URL]}}
    }
    assert "--data-dir" not in capsys.readouterr().out + "".join(_files(tmp_path, "claude-code"))


def test_claude_code_user_scope_writes_the_hooks_and_prints_the_mcp_add_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _remote("claude-code", tmp_path, "--scope", "user") == 0
    assert _commands(_json(tmp_path / CLAUDE), "UserPromptSubmit") == [
        f"memtrunk hook recall --url {URL}"
    ]
    assert not (tmp_path / CLAUDE_SERVERS).exists()
    err = capsys.readouterr().err
    assert f"Run: claude mcp add --scope user memtrunk -- memtrunk mcp --url {URL}\n" in err
    assert "--data-dir" not in err


def test_codex_writes_notify_and_a_server_that_lists_the_key_variable(tmp_path: Path) -> None:
    assert _remote("codex", tmp_path) == 0
    text = (tmp_path / CODEX).read_text()
    assert tomllib.loads(text) == {
        "notify": ["memtrunk", "hook", "capture-turn", "--url", URL],
        "mcp_servers": {
            "memtrunk": {
                "command": "memtrunk",
                "args": ["mcp", "--url", URL],
                "env_vars": [KEY_VARIABLE],
            }
        },
    }
    assert "--data-dir" not in text


def test_gemini_writes_hooks_and_a_server_that_references_the_key_variable(
    tmp_path: Path,
) -> None:
    assert _remote("gemini", tmp_path) == 0
    settings = _json(tmp_path / GEMINI)
    assert settings["mcpServers"] == {
        "memtrunk": {
            "command": "memtrunk",
            "args": ["mcp", "--url", URL],
            "env": {KEY_VARIABLE: f"${KEY_VARIABLE}"},
        }
    }
    assert _commands(settings, "BeforeAgent") == [f"memtrunk hook recall --url {URL}"]
    assert _commands(settings, "AfterAgent") == [
        f"memtrunk hook capture-turn --url {URL}",
        f"memtrunk hook consolidate --url {URL}",
    ]
    assert "--data-dir" not in (tmp_path / GEMINI).read_text()


def test_cursor_writes_a_server_that_references_the_key_variable(tmp_path: Path) -> None:
    assert _remote("cursor", tmp_path) == 0
    assert _json(tmp_path / CURSOR) == {
        "mcpServers": {
            "memtrunk": {
                "command": "memtrunk",
                "args": ["mcp", "--url", URL],
                "env": {KEY_VARIABLE: f"${{env:{KEY_VARIABLE}}}"},
            }
        }
    }


@pytest.mark.parametrize("client", list(_CLIENT_FILES))
def test_the_key_never_reaches_a_file_the_output_or_the_environment_of_the_files(
    client: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    assert _remote(client, tmp_path) == 0
    captured = capsys.readouterr()
    assert KEY not in captured.out + captured.err + "".join(_files(tmp_path, client).values())
    assert f"{KEY_VARIABLE} is not set" not in captured.err


@pytest.mark.parametrize("argv", [["--key", KEY], [f"--key={KEY}"], ["--key"]])
def test_key_is_refused_with_nothing_written_and_the_value_never_shown(
    argv: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _remote("codex", tmp_path, *argv) == 2
    captured = capsys.readouterr()
    assert (
        f"hooks install never writes a key. Export {KEY_VARIABLE} in the environment where the "
        "agent starts." in captured.err
    )
    assert KEY not in captured.out + captured.err
    assert not (tmp_path / ".codex").exists()


def test_key_is_refused_in_local_mode_too_and_help_hides_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _install("cursor", tmp_path, "--key", KEY) == 2
    assert not (tmp_path / ".cursor").exists()
    capsys.readouterr()
    assert _run("hooks", "install", "--help") == 0
    assert "--key" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("raw", "stored"),
    [
        ("https://memory.example.test", "https://memory.example.test"),
        ("https://memory.example.test/", "https://memory.example.test"),
        ("https://memory.example.test:8443", "https://memory.example.test:8443"),
        ("https://memory.example.test/memory/v1/", "https://memory.example.test/memory/v1"),
        ("http://127.0.0.1:8080", "http://127.0.0.1:8080"),
        ("http://127.1.2.3", "http://127.1.2.3"),
        ("http://localhost", "http://localhost"),
        ("http://[::1]:9", "http://[::1]:9"),
        ("https://[2001:db8::1]:9", "https://[2001:db8::1]:9"),
        ("HTTPS://memory.example.test", "https://memory.example.test"),
        ("Http://LOCALHOST:8080/Memory/", "http://LOCALHOST:8080/Memory"),
    ],
)
def test_url_rule_accepts(raw: str, stored: str, tmp_path: Path) -> None:
    assert hooks_cli._remote_url(raw) == stored
    assert _remote("cursor", tmp_path, url=raw) == 0
    assert _json(tmp_path / CURSOR)["mcpServers"]["memtrunk"]["args"] == ["mcp", "--url", stored]


@pytest.mark.parametrize(
    "raw",
    [
        "http://example.com",
        "http://127.0.0.1.example.com",
        "http://localhost.example.com",
        "ftp://example.com",
        "file:///x",
        "example.com",
        "https://u:p@example.com",
        "https://u@example.com",
        "https://example.com?x=1",
        "https://example.com/path?",
        "https://example.com#f",
        "https://",
        "https:///path",
        "",
        "https://exam ple.com",
        " https://example.com",
        "https://example.com\n",
        "https://example.com\x00",
        "https://example.com:notaport",
        "https://example.com:99999",
        "https://example.com:0",
        "https://example.com:0/path",
        "http://127.0.0.1:0",
        "https://[::1",
        "https://exa_mple$.com",
    ],
)
def test_url_rule_rejects_and_never_repeats_the_url(
    raw: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _remote("claude-code", tmp_path, url=raw) == 2
    err = capsys.readouterr().err
    assert "argument --url: the URL" in err
    assert raw.strip() not in err or not raw.strip()
    assert not (tmp_path / ".claude").exists()


def test_a_credential_in_the_url_is_never_repeated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _remote("cursor", tmp_path, url=f"https://user:{KEY}@memory.example.test") == 2
    captured = capsys.readouterr()
    assert KEY not in captured.out + captured.err


def test_url_with_an_explicit_data_dir_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _remote("codex", tmp_path, "--data-dir", str(tmp_path / "data")) == 2
    assert "not allowed with argument" in capsys.readouterr().err
    assert not (tmp_path / ".codex").exists()


def test_the_environment_url_does_not_select_remote_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMTRUNK_MEMORY_URL", URL)
    assert _install("cursor", tmp_path) == 0
    assert "--url" not in (tmp_path / CURSOR).read_text()


def test_the_output_names_the_mode_the_missing_model_and_the_key_variable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fetch: _Fetch
) -> None:
    assert _remote("gemini", tmp_path) == 0
    err = capsys.readouterr().err.splitlines()
    assert err[0] == f"hooks install: remote mode, service {URL}"
    assert err[1] == f"hooks install: wrote {tmp_path / GEMINI}"
    assert err[2:] == [
        "hooks install: remote mode needs no local database and no embedding model, "
        "so the model download is skipped.",
        f"hooks install: export {KEY_VARIABLE} in the environment where the agent starts. "
        "The hooks and the MCP entry read the key from that variable. "
        "The key is never written to a file.",
        f"hooks install: {KEY_VARIABLE} is not set in this shell.",
    ]
    assert fetch.calls == []


@pytest.mark.parametrize(
    ("url", "origin"),
    [
        ("https://memory.example.test/t/secret-path-token", "https://memory.example.test"),
        ("https://memory.example.test:8443/a/b/", "https://memory.example.test:8443"),
        ("http://[::1]:9/token", "http://[::1]:9"),
        ("HTTPS://memory.example.test/token", "https://memory.example.test"),
    ],
)
def test_the_mode_line_shows_the_origin_only_and_the_file_keeps_the_path(
    url: str, origin: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _remote("cursor", tmp_path, url=url) == 0
    err = capsys.readouterr().err
    assert err.splitlines()[0] == f"hooks install: remote mode, service {origin}"
    assert "token" not in err
    assert _json(tmp_path / CURSOR)["mcpServers"]["memtrunk"]["args"] == [
        "mcp",
        "--url",
        hooks_cli._remote_url(url),
    ]


def test_the_missing_key_note_goes_when_the_variable_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    assert _remote("gemini", tmp_path) == 0
    assert "is not set" not in capsys.readouterr().err


def test_remote_mode_never_fetches_the_model_and_local_mode_still_does(
    tmp_path: Path, fetch: _Fetch
) -> None:
    assert _remote("cursor", tmp_path / "remote") == 0
    assert _remote("cursor", tmp_path / "dry", "--dry-run") == 0
    assert fetch.calls == []
    assert _install("cursor", tmp_path / "local") == 0
    assert fetch.calls == ["memtrunk"]


def test_remote_mode_does_not_look_for_older_local_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_data_dir: str) -> None:
        raise AssertionError("remote mode looked at the local data directory")

    monkeypatch.setattr(hooks_cli, "_warn_about_older_data", fail)
    assert _remote("cursor", tmp_path) == 0


@pytest.mark.parametrize("client", list(_CLIENT_FILES))
def test_a_second_install_with_the_same_url_changes_nothing(
    client: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _remote(client, tmp_path) == 0
    first = _files(tmp_path, client)
    capsys.readouterr()
    assert _remote(client, tmp_path) == 0
    assert _files(tmp_path, client) == first
    lines = [x for x in capsys.readouterr().err.splitlines() if x.startswith("hooks install: /")]
    assert lines == [
        f"hooks install: {tmp_path / name} unchanged" for name in _CLIENT_FILES[client]
    ]


@pytest.mark.parametrize("client", list(_CLIENT_FILES))
def test_dry_run_and_print_write_nothing(client: str, tmp_path: Path) -> None:
    assert _remote(client, tmp_path, "--dry-run") == 0
    assert _remote(client, tmp_path, "--print") == 0
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("client", list(_CLIENT_FILES))
def test_a_changed_url_replaces_only_our_entries(client: str, tmp_path: Path) -> None:
    assert _remote(client, tmp_path) == 0
    assert _remote(client, tmp_path, url=OTHER_URL) == 0
    text = "".join(_files(tmp_path, client).values())
    assert URL not in text
    assert text.count(f"--url {OTHER_URL}") + text.count(f'"{OTHER_URL}"') >= 1
    for name in (CLAUDE, GEMINI):
        if (path := tmp_path / name).exists():
            settings = _json(path)
            commands = [c for event in settings["hooks"] for c in _commands(settings, event)]
            assert len(commands) == len(set(commands)) == 3


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _foreign_json(*, with_hooks: bool) -> str:
    settings: dict[str, Any] = {
        "theme": "dark",
        "mcpServers": {"other": {"command": "other-server", "args": ["--x"]}},
    }
    if with_hooks:
        settings["hooks"] = {
            "UserPromptSubmit": [{"hooks": [{"type": "command", "command": "their-recall"}]}]
        }
    return json.dumps(settings)


@pytest.mark.parametrize(("first", "second"), [("local", "remote"), ("remote", "local")])
@pytest.mark.parametrize("client", ["gemini", "cursor"])
def test_a_mode_switch_replaces_the_server_and_keeps_foreign_entries(
    client: str, first: str, second: str, tmp_path: Path
) -> None:
    name = _CLIENT_FILES[client][0]
    _write(tmp_path / name, _foreign_json(with_hooks=client == "gemini"))
    modes = {
        "local": lambda: _install(client, tmp_path, "--data-dir", str(tmp_path / "data")),
        "remote": lambda: _remote(client, tmp_path),
    }
    assert modes[first]() == 0
    assert modes[second]() == 0
    settings = _json(tmp_path / name)
    assert settings["theme"] == "dark"
    assert settings["mcpServers"]["other"] == {"command": "other-server", "args": ["--x"]}
    entry = settings["mcpServers"]["memtrunk"]
    if second == "remote":
        assert entry["args"] == ["mcp", "--url", URL]
        assert KEY_VARIABLE in entry["env"]
    else:
        assert entry == {
            "command": "memtrunk",
            "args": ["mcp", "--data-dir", str(tmp_path / "data")],
        }


@pytest.mark.parametrize(("first", "second"), [("local", "remote"), ("remote", "local")])
def test_a_mode_switch_replaces_the_claude_hooks_and_server_and_keeps_foreign_ones(
    first: str, second: str, tmp_path: Path
) -> None:
    _write(tmp_path / CLAUDE, _foreign_json(with_hooks=True))
    _write(tmp_path / CLAUDE_SERVERS, _foreign_json(with_hooks=False))
    data_dir = str(tmp_path / "data")
    modes = {
        "local": lambda: _install("claude-code", tmp_path, "--data-dir", data_dir),
        "remote": lambda: _remote("claude-code", tmp_path),
    }
    for mode in (first, second, first, second):
        assert modes[mode]() == 0
    settings = _json(tmp_path / CLAUDE)
    wanted = f"--url {URL}" if second == "remote" else f"--data-dir {data_dir}"
    assert _commands(settings, "UserPromptSubmit") == [
        "their-recall",
        f"memtrunk hook recall {wanted}",
    ]
    assert _commands(settings, "Stop") == [
        f"memtrunk hook capture-turn {wanted}",
        f"memtrunk hook consolidate {wanted}",
    ]
    servers = _json(tmp_path / CLAUDE_SERVERS)["mcpServers"]
    assert servers["other"] == {"command": "other-server", "args": ["--x"]}
    assert servers["memtrunk"]["args"] == (
        ["mcp", "--url", URL] if second == "remote" else ["mcp", "--data-dir", data_dir]
    )
    assert "env" not in servers["memtrunk"]


def test_three_installs_leave_no_duplicate_hooks(tmp_path: Path) -> None:
    for _ in range(3):
        assert _remote("claude-code", tmp_path) == 0
    assert _commands(_json(tmp_path / CLAUDE), "Stop") == [
        f"memtrunk hook capture-turn --url {URL}",
        f"memtrunk hook consolidate --url {URL}",
    ]


def test_a_foreign_memtrunk_server_stays_in_remote_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    foreign = {"mcpServers": {"memtrunk": {"command": "other-memtrunk", "args": ["serve"]}}}
    _write(tmp_path / CURSOR, json.dumps(foreign))
    assert _remote("cursor", tmp_path) == 0
    assert _json(tmp_path / CURSOR) == foreign
    assert "runs another command" in capsys.readouterr().err


_FOREIGN_CODEX = """\
approval_policy = "never"

[mcp_servers.other]
command = "other"
"""


@pytest.mark.parametrize(("first", "second"), [("local", "remote"), ("remote", "local")])
def test_codex_mode_switch_updates_our_entries_and_keeps_the_rest(
    first: str, second: str, tmp_path: Path
) -> None:
    _write(tmp_path / CODEX, _FOREIGN_CODEX)
    data_dir = str(tmp_path / "data")
    modes = {
        "local": lambda: _install("codex", tmp_path, "--data-dir", data_dir),
        "remote": lambda: _remote("codex", tmp_path),
    }
    for mode in (first, second, first, second):
        assert modes[mode]() == 0
    config = tomllib.loads((tmp_path / CODEX).read_text())
    target = ["--url", URL] if second == "remote" else ["--data-dir", data_dir]
    assert config["notify"] == ["memtrunk", "hook", "capture-turn", *target]
    assert config["approval_policy"] == "never"
    assert config["mcp_servers"]["other"] == {"command": "other"}
    server = config["mcp_servers"]["memtrunk"]
    assert server["args"] == ["mcp", *target]
    assert server.get("env_vars") == ([KEY_VARIABLE] if second == "remote" else None)
    assert (tmp_path / CODEX).read_text().count("[mcp_servers.memtrunk]") == 1


def test_codex_remote_install_keeps_the_names_the_user_listed_and_a_user_notify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(
        tmp_path / CODEX,
        'notify = ["their-notifier"]\n\n[mcp_servers.memtrunk]\ncommand = "memtrunk"\n'
        'args = ["mcp", "--data-dir", "/old"]\nenv_vars = ["THEIR_VARIABLE"]\n'
        'startup_timeout_sec = 20\n\n[mcp_servers.other]\ncommand = "other"\n',
    )
    assert _remote("codex", tmp_path) == 0
    config = tomllib.loads((tmp_path / CODEX).read_text())
    assert config["notify"] == ["their-notifier"]
    server = config["mcp_servers"]["memtrunk"]
    assert server["env_vars"] == ["THEIR_VARIABLE", KEY_VARIABLE]
    assert (server["args"], server["startup_timeout_sec"]) == (["mcp", "--url", URL], 20)
    assert "notify is already set" in capsys.readouterr().err
    assert _remote("codex", tmp_path) == 0
    assert tomllib.loads((tmp_path / CODEX).read_text()) == config
    assert _install("codex", tmp_path, "--data-dir", "/new") == 0
    server = tomllib.loads((tmp_path / CODEX).read_text())["mcp_servers"]["memtrunk"]
    assert server["env_vars"] == ["THEIR_VARIABLE"]
    assert server["args"] == ["mcp", "--data-dir", "/new"]


def test_codex_inline_server_gets_a_note_with_the_args_and_the_env_vars(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(
        tmp_path / CODEX,
        '[mcp_servers]\nmemtrunk = { command = "memtrunk", args = ["mcp", "--data-dir", "/old"] }\n',
    )
    assert _remote("codex", tmp_path) == 0
    err = capsys.readouterr().err
    assert "the memtrunk server is not a [mcp_servers.memtrunk] table" in err
    assert f'Set them to ["mcp", "--url", "{URL}"] and its env_vars to ["{KEY_VARIABLE}"]' in err


def test_remote_install_does_not_set_the_key_in_the_command_line_of_the_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    assert _remote("claude-code", tmp_path) == 0
    assert KEY not in "".join(_files(tmp_path, "claude-code").values())
    assert "--key" not in "".join(_files(tmp_path, "claude-code").values())


class _Stub:
    """A loopback memory service: it records each request and answers every tool call."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append(
                    {
                        "method": self.command,
                        "path": self.path,
                        "authorization": self.headers.get("Authorization"),
                        "rpc": body,
                    }
                )
                tool = body.get("params", {}).get("name")
                structured = {"formatted": RECALLED} if tool == "memory_recall" else {}
                result = {
                    "content": [{"type": "text", "text": "ok"}],
                    "structuredContent": structured,
                }
                payload = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload.encode())

            def log_message(self, *_args: object) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}"


@pytest.fixture
def stub() -> Iterator[_Stub]:
    service = _Stub()
    service.thread.start()
    yield service
    service.server.shutdown()
    service.server.server_close()


def _hook(monkeypatch: pytest.MonkeyPatch, name: str, url: str, event: dict[str, Any]) -> int:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
    return _run("hook", name, "--url", url)


def test_the_recall_hook_prints_the_context_the_service_returns_and_sends_the_key(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    event = {
        "session_id": "s1",
        "cwd": "/work/app",
        "hook_event_name": "UserPromptSubmit",
        "prompt": "which release branch",
    }
    assert _hook(monkeypatch, "recall", stub.url, event) == 0
    output = json.loads(capsys.readouterr().out)
    assert output == {
        "hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": RECALLED},
        "additionalContext": RECALLED,
    }
    (request,) = stub.requests
    assert (request["method"], request["path"]) == ("POST", "/mcp")
    assert request["authorization"] == f"Bearer {KEY}"
    rpc = request["rpc"]
    assert (rpc["method"], rpc["params"]["name"]) == ("tools/call", "memory_recall")
    assert rpc["params"]["arguments"] == {
        "query": "which release branch",
        "project": "/work/app",
        "session_id": "s1",
    }


def test_the_capture_turn_hook_sends_memory_capture_turn_to_the_service(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    event = {
        "session_id": "s1",
        "cwd": "/work/app",
        "hook_event_name": "AfterAgent",
        "prompt": "Add a health check",
        "prompt_response": "Added /healthz.",
    }
    assert _hook(monkeypatch, "capture-turn", stub.url, event) == 0
    (request,) = stub.requests
    assert (request["method"], request["path"]) == ("POST", "/mcp")
    assert request["authorization"] == f"Bearer {KEY}"
    rpc = request["rpc"]
    assert (rpc["method"], rpc["params"]["name"]) == ("tools/call", "memory_capture_turn")
    arguments = rpc["params"]["arguments"]
    assert set(arguments) == {"session_id", "project", "turns"}
    assert (arguments["session_id"], arguments["project"]) == ("s1", "/work/app")
    assert [turn["content"] for turn in arguments["turns"]] == [
        "Add a health check",
        "Added /healthz.",
    ]


def test_the_consolidate_hook_sends_memory_consolidate_and_no_key_means_no_header(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    event = {"session_id": "s1", "cwd": "/work/app", "hook_event_name": "Stop"}
    assert _hook(monkeypatch, "consolidate", stub.url, event) == 0
    (request,) = stub.requests
    assert request["authorization"] is None
    assert request["rpc"]["params"]["name"] == "memory_consolidate"


def test_the_mcp_server_in_remote_mode_forwards_to_the_service_and_needs_no_local_settings(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "no-such-provider")
    reset_settings_caches()
    assert hooks_cli.settings_problem()
    call = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {"name": "memory_recall", "arguments": {"query": "q", "project": "/p"}},
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(call) + "\n"))
    assert _run("mcp", "--url", stub.url) == 0
    reply = json.loads(capsys.readouterr().out)
    assert reply["result"]["structuredContent"] == {"formatted": RECALLED}
    (request,) = stub.requests
    assert request["authorization"] == f"Bearer {KEY}"


def test_the_local_mcp_server_still_stops_on_a_bad_local_setting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "no-such-provider")
    reset_settings_caches()
    assert _run("mcp") == 1
    assert capsys.readouterr().err.startswith("memtrunk mcp: ")


@pytest.mark.parametrize(
    ("flags", "blocked"), [(["--http", "--url"], True), (["--url"], False)], ids=["http", "stdio"]
)
def test_the_mcp_server_checks_the_local_settings_only_when_it_serves_http_or_has_no_url(
    flags: list[str],
    blocked: bool,
    stub: _Stub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "no-such-provider")
    reset_settings_caches()
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert _run("mcp", *flags, stub.url) == (1 if blocked else 0)
    assert capsys.readouterr().err.startswith("memtrunk mcp: ") is blocked


_PROMPT = "which release branch"
_GATEWAY_BLOCK = "<recalled_memory>\n- gateway copy\n</recalled_memory>"


@pytest.mark.parametrize(
    "content",
    [
        f"{_PROMPT}\n\n{RECALLED}",
        [{"type": "text", "text": _PROMPT}, {"type": "text", "text": RECALLED}],
        [
            {"type": "text", "text": _PROMPT},
            {"type": "text", "text": f"<system-reminder>\n{RECALLED}\n</system-reminder>"},
        ],
    ],
)
def test_the_gateway_skips_its_injection_when_the_turn_holds_the_hook_recall_text(
    content: Any,
) -> None:
    out = {"messages": [{"role": "user", "content": content}]}
    before = json.dumps(out)
    assert inject_memory(out, _GATEWAY_BLOCK) is False
    assert json.dumps(out) == before


def test_the_gateway_injects_when_the_turn_has_no_recalled_memory() -> None:
    out = {"messages": [{"role": "user", "content": [{"type": "text", "text": _PROMPT}]}]}
    assert inject_memory(out, _GATEWAY_BLOCK) is True
    assert out["messages"][0]["content"][-1] == {"type": "text", "text": _GATEWAY_BLOCK}


def test_the_recall_text_of_the_service_code_carries_the_marker_the_gateway_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'memory.db'}")
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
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
    assert _run("mcp") == 0
    capsys.readouterr()
    event = {"cwd": "/work/proj", "hook_event_name": "UserPromptSubmit", "prompt": _PROMPT}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
    assert _run("hook", "recall") == 0
    context = json.loads(capsys.readouterr().out)["additionalContext"]
    assert context.startswith("<recalled_memory>") and "release branch is develop" in context
    out = {"messages": [{"role": "user", "content": [{"type": "text", "text": context}]}]}
    assert inject_memory(out, _GATEWAY_BLOCK) is False
