"""``memtrunk hooks install`` owns one data directory and fetches the model; ``--data-dir`` on
``hook`` and ``mcp`` makes the hook and MCP processes open the same database file."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tomllib
import uuid
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory import __main__ as cli
from memtrunk_memory import hooks_cli
from memtrunk_memory.clients.local_embedder import LocalModelError
from tests.local_engine_support import fastembed_installed
from tests.settings_support import reset_settings_caches

CLAUDE = ".claude/settings.json"
GEMINI = ".gemini/settings.json"
_ENV_NAMES = (
    "MEMORY_EMBEDDING_PROVIDER",
    "MEMORY_EMBEDDER_URL",
    "MEMORY_DATABASE_URL",
    "MEMTRUNK_CONFIG_DIR",
)


class _Model:
    """Stands in for ``ensure_model``: it records each call and downloads nothing."""

    def __init__(self, failure: Exception | None = None) -> None:
        self.calls = 0
        self.failure = failure

    def __call__(self, *_args: object) -> Path:
        self.calls += 1
        if self.failure:
            raise self.failure
        return Path("/models/cache")


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Model:
    """A home directory with no memtrunk settings, the provider rule at ``local``, no download."""
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    reset_settings_caches()
    fastembed_installed(monkeypatch, True)
    fake = _Model()
    monkeypatch.setattr(hooks_cli, "ensure_model", fake, raising=False)
    return fake


def _install(client: str, target: Path, *extra: str) -> int:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["hooks", "install", "--client", client, "--target-dir", str(target), *extra])
    return int(exit_info.value.code or 0)


def _settings(target: Path, relative: str = CLAUDE) -> dict[str, Any]:
    return json.loads((target / relative).read_text(encoding="utf-8"))


def _commands(settings: dict[str, Any], event: str) -> list[str]:
    return [h["command"] for group in settings["hooks"][event] for h in group["hooks"]]


def test_install_writes_the_data_directory_into_every_command(
    tmp_path: Path, model: _Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert _install("claude-code", tmp_path, "--data-dir", "relative/dir") == 0
    data_dir = str(tmp_path / "relative" / "dir")
    settings = _settings(tmp_path)
    assert _commands(settings, "UserPromptSubmit") == [
        f"memtrunk hook recall --data-dir {data_dir}"
    ]
    assert _commands(settings, "Stop") == [
        f"memtrunk hook capture-turn --data-dir {data_dir}",
        f"memtrunk hook consolidate --data-dir {data_dir}",
    ]
    assert "mcpServers" not in settings
    assert _settings(tmp_path, ".mcp.json")["mcpServers"]["memtrunk"] == {
        "command": "memtrunk",
        "args": ["mcp", "--data-dir", data_dir],
    }


def test_install_quotes_a_data_directory_with_a_space(tmp_path: Path, model: _Model) -> None:
    data_dir = str(tmp_path / "my data")
    assert _install("claude-code", tmp_path, "--data-dir", data_dir) == 0
    (recall,) = _commands(_settings(tmp_path), "UserPromptSubmit")
    assert shlex.split(recall) == ["memtrunk", "hook", "recall", "--data-dir", data_dir]


def test_install_defaults_the_data_directory_to_the_home_directory(
    tmp_path: Path, model: _Model
) -> None:
    assert _install("gemini", tmp_path) == 0
    data_dir = str(tmp_path / "home" / ".memtrunk")
    settings = _settings(tmp_path, GEMINI)
    assert settings["mcpServers"]["memtrunk"]["args"] == ["mcp", "--data-dir", data_dir]
    assert _commands(settings, "BeforeAgent") == [f"memtrunk hook recall --data-dir {data_dir}"]


def test_install_writes_the_data_directory_for_codex(tmp_path: Path, model: _Model) -> None:
    assert _install("codex", tmp_path, "--data-dir", "/srv/data") == 0
    config = tomllib.loads((tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8"))
    assert config["mcp_servers"]["memtrunk"]["args"] == ["mcp", "--data-dir", "/srv/data"]
    assert config["notify"] == ["memtrunk", "hook", "capture-turn", "--data-dir", "/srv/data"]


def test_install_keeps_the_settings_and_hooks_that_it_does_not_own(
    tmp_path: Path, model: _Model
) -> None:
    path = tmp_path / CLAUDE
    path.parent.mkdir()
    existing = {
        "theme": "dark",
        "hooks": {
            "Stop": [{"hooks": [{"type": "command", "command": "echo done"}]}],
            "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "lint"}]}],
        },
    }
    path.write_text(json.dumps(existing), encoding="utf-8")
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/data") == 0
    settings = _settings(tmp_path)
    assert settings["theme"] == "dark"
    assert settings["hooks"]["PreToolUse"] == existing["hooks"]["PreToolUse"]
    assert _commands(settings, "Stop")[0] == "echo done"
    assert len(_commands(settings, "Stop")) == 3


def test_a_second_install_replaces_the_commands_of_the_first_in_place(
    tmp_path: Path, model: _Model
) -> None:
    path = tmp_path / CLAUDE
    path.parent.mkdir()
    old = {
        "hooks": {
            "UserPromptSubmit": [
                {"hooks": [{"type": "command", "command": "memtrunk hook recall"}]}
            ],
            "Stop": [
                {"hooks": [{"type": "command", "command": "memtrunk hook capture-turn"}]},
                {"hooks": [{"type": "command", "command": "memtrunk hook consolidate"}]},
            ],
        }
    }
    path.write_text(json.dumps(old), encoding="utf-8")
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/data") == 0
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/data") == 0
    settings = _settings(tmp_path)
    assert _commands(settings, "UserPromptSubmit") == ["memtrunk hook recall --data-dir /srv/data"]
    assert _commands(settings, "Stop") == [
        "memtrunk hook capture-turn --data-dir /srv/data",
        "memtrunk hook consolidate --data-dir /srv/data",
    ]
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/other") == 0
    assert _commands(_settings(tmp_path), "Stop") == [
        "memtrunk hook capture-turn --data-dir /srv/other",
        "memtrunk hook consolidate --data-dir /srv/other",
    ]


@pytest.mark.parametrize("flag", ["--dry-run", "--print"])
def test_a_dry_run_writes_and_downloads_nothing(
    tmp_path: Path, model: _Model, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    assert _install("claude-code", tmp_path, flag) == 0
    assert not any(tmp_path.iterdir())
    assert model.calls == 0
    err = capsys.readouterr().err
    assert "wrote" not in err
    assert "model" not in err


def test_install_fetches_the_model_once_and_says_so(
    tmp_path: Path, model: _Model, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _install("claude-code", tmp_path) == 0
    assert model.calls == 1
    assert "the embedding model is ready in /models/cache" in capsys.readouterr().err


def test_no_model_download_downloads_nothing(tmp_path: Path, model: _Model) -> None:
    assert _install("claude-code", tmp_path, "--no-model-download") == 0
    assert model.calls == 0
    assert (tmp_path / CLAUDE).is_file()


@pytest.mark.parametrize(
    "failure",
    [LocalModelError("the cache is empty and HF_HUB_OFFLINE is set"), OSError("no network")],
)
def test_a_failed_download_keeps_the_install_and_prints_one_line(
    tmp_path: Path, model: _Model, capsys: pytest.CaptureFixture[str], failure: Exception
) -> None:
    model.failure = failure
    assert _install("claude-code", tmp_path) == 0
    assert (tmp_path / CLAUDE).is_file()
    lines = [line for line in capsys.readouterr().err.splitlines() if "model" in line]
    assert len(lines) == 1
    assert "lexical" in lines[0]
    assert "memtrunk model fetch" in lines[0]


@pytest.mark.parametrize(
    ("env", "fastembed"),
    [
        ({}, False),
        ({"MEMORY_EMBEDDING_PROVIDER": "none"}, True),
        ({"MEMORY_EMBEDDER_URL": "http://e"}, True),
    ],
    ids=["no fastembed", "provider none", "embedder url"],
)
def test_install_fetches_no_model_when_the_provider_is_not_local(
    tmp_path: Path,
    model: _Model,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    fastembed: bool,
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    reset_settings_caches()
    fastembed_installed(monkeypatch, fastembed)
    assert _install("claude-code", tmp_path) == 0
    assert model.calls == 0


def test_model_fetch_fetches_and_reports_a_failure_with_one_line(
    model: _Model, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["model", "fetch"])
    assert exit_info.value.code == 0
    assert "the embedding model is ready in /models/cache" in capsys.readouterr().err

    model.failure = LocalModelError("no network")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["model", "fetch"])
    assert exit_info.value.code == 1
    assert capsys.readouterr().err.strip() == "model fetch: no network"


def _clean_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MEMORY_", "MEMTRUNK_"))}
    return (
        env
        | {
            "PYTHONPATH": os.pathsep.join(sys.path),
            "MEMORY_EMBEDDING_PROVIDER": "none",
            "MEMORY_RERANKER_PROVIDER": "none",
        }
        | extra
    )


def _run_hook_process(
    name: str,
    data_dir: Path | None,
    cwd: Path,
    event: dict[str, Any],
    **env: str,
) -> str:
    """Run a hook that reads its event from a file, so no stdin pipe is left to close. With no
    *data_dir* the hook runs as an older install did, in ``./data`` of *cwd*."""
    event_file = cwd / f"event-{uuid.uuid4().hex}.json"
    event_file.write_text(json.dumps(event))
    with event_file.open() as stdin:
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "memtrunk_memory",
                "hook",
                name,
                *(["--data-dir", str(data_dir)] if data_dir else []),
            ],
            stdin=stdin,
            capture_output=True,
            text=True,
            env=_clean_env(**env),
            cwd=cwd,
            timeout=120,
        )
    assert done.returncode == 0
    assert done.stderr == ""
    return done.stdout


def test_a_hook_and_the_mcp_server_open_the_same_database_file(tmp_path: Path) -> None:
    data_dir = tmp_path / "chosen" / "data"
    hook_cwd, mcp_cwd = tmp_path / "project-a", tmp_path / "project-b"
    hook_cwd.mkdir()
    mcp_cwd.mkdir()
    event = {
        "session_id": "s1",
        "cwd": "/work/zorblax",
        "prompt": "What is the zorblaxian flumph allocator limit?",
        "last_assistant_message": "The zorblaxian flumph allocator limit is 48 megabytes.",
    }
    assert _run_hook_process("capture-turn", data_dir, hook_cwd, event) == ""

    process = subprocess.Popen(
        [sys.executable, "-m", "memtrunk_memory", "mcp", "--data-dir", str(data_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_clean_env(),
        cwd=mcp_cwd,
        text=True,
    )
    assert process.stdin and process.stdout

    def call(method: str, params: dict[str, Any], number: int) -> dict[str, Any]:
        message = {"jsonrpc": "2.0", "id": number, "method": method, "params": params}
        process.stdin.write(json.dumps(message) + "\n")  # type: ignore[union-attr]
        process.stdin.flush()  # type: ignore[union-attr]
        return json.loads(process.stdout.readline())  # type: ignore[union-attr]

    call("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {}}, 1)
    recalled = call(
        "tools/call",
        {
            "name": "memory_recall",
            "arguments": {"query": "zorblaxian flumph", "project": "/work/zorblax"},
        },
        2,
    )
    process.stdin.close()
    process.wait(timeout=60)
    assert "48 megabytes" in json.dumps(recalled)
    assert (data_dir / "memtrunk.db").is_file()
    assert not (hook_cwd / "data").exists()
    assert not (mcp_cwd / "data").exists()


_OLD_CODEX = """model = "gpt-5"
notify = [
  "memtrunk",
  "hook",
  "capture-turn",
]

[mcp_servers.other]
command = "x"

[mcp_servers.memtrunk]
command = "memtrunk"
args = ["mcp"]
"""


def _codex_config(tmp_path: Path) -> Path:
    return tmp_path / ".codex" / "config.toml"


def test_an_old_codex_config_gets_the_data_directory_and_a_second_run_changes_nothing(
    tmp_path: Path, model: _Model, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _codex_config(tmp_path)
    path.parent.mkdir()
    path.write_text(_OLD_CODEX, encoding="utf-8")
    assert _install("codex", tmp_path, "--data-dir", "/srv/data") == 0
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    assert config["model"] == "gpt-5"
    assert config["notify"] == ["memtrunk", "hook", "capture-turn", "--data-dir", "/srv/data"]
    assert config["mcp_servers"]["memtrunk"] == {
        "command": "memtrunk",
        "args": ["mcp", "--data-dir", "/srv/data"],
    }
    assert config["mcp_servers"]["other"] == {"command": "x"}
    assert f"hooks install: updated {path}" in capsys.readouterr().err

    written = path.read_text(encoding="utf-8")
    assert _install("codex", tmp_path, "--data-dir", "/srv/data") == 0
    assert path.read_text(encoding="utf-8") == written
    assert f"hooks install: {path} unchanged" in capsys.readouterr().err

    assert _install("codex", tmp_path, "--data-dir", "/srv/other") == 0
    assert tomllib.loads(path.read_text(encoding="utf-8"))["notify"][-1] == "/srv/other"


def test_a_codex_notify_and_server_that_the_user_owns_stay(
    tmp_path: Path, model: _Model, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _codex_config(tmp_path)
    path.parent.mkdir()
    path.write_text(
        'notify = ["notify-send", "Codex"]\n\n[mcp_servers.memtrunk]\n'
        'command = "my-wrapper"\nargs = ["mcp"]\n',
        encoding="utf-8",
    )
    before = path.read_text(encoding="utf-8")
    assert _install("codex", tmp_path, "--data-dir", "/srv/data") == 0
    assert path.read_text(encoding="utf-8") == before
    err = capsys.readouterr().err
    assert "notify is already set" in err
    assert f"hooks install: {path} unchanged" in err


def test_a_codex_config_with_crlf_line_ends_keeps_them(
    tmp_path: Path, model: _Model, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _codex_config(tmp_path)
    path.parent.mkdir()
    path.write_bytes(_OLD_CODEX.replace("\n", "\r\n").encode())
    assert _install("codex", tmp_path, "--data-dir", "/srv/data") == 0
    written = path.read_bytes()
    assert b"--data-dir" in written
    assert b"\n" not in written.replace(b"\r\n", b"")
    config = tomllib.loads(written.decode())
    assert config["mcp_servers"]["memtrunk"]["args"] == ["mcp", "--data-dir", "/srv/data"]
    assert f"hooks install: updated {path}" in capsys.readouterr().err

    assert _install("codex", tmp_path, "--data-dir", "/srv/data") == 0
    assert path.read_bytes() == written
    assert f"hooks install: {path} unchanged" in capsys.readouterr().err


def test_a_json_config_with_crlf_line_ends_keeps_them(tmp_path: Path, model: _Model) -> None:
    path = tmp_path / CLAUDE
    path.parent.mkdir()
    path.write_bytes(b'{\r\n  "model": "opus"\r\n}\r\n')
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/data") == 0
    written = path.read_bytes()
    assert b"\r\n" in written
    assert b"\n" not in written.replace(b"\r\n", b"")
    assert json.loads(written)["model"] == "opus"


def test_a_codex_server_written_as_an_inline_table_says_that_its_args_stay(
    tmp_path: Path, model: _Model, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _codex_config(tmp_path)
    path.parent.mkdir()
    path.write_text(
        '[mcp_servers]\nmemtrunk = { command = "memtrunk", args = ["mcp"] }\n', encoding="utf-8"
    )
    assert _install("codex", tmp_path, "--data-dir", "/srv/data") == 0
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    assert config["mcp_servers"]["memtrunk"]["args"] == ["mcp"]
    assert config["notify"][-1] == "/srv/data"
    err = capsys.readouterr().err
    assert "the memtrunk server is not a [mcp_servers.memtrunk] table" in err
    assert '["mcp", "--data-dir", "/srv/data"]' in err


def test_claude_code_says_wrote_then_unchanged_and_keeps_the_layout_of_the_file(
    tmp_path: Path, model: _Model, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/data") == 0
    path = tmp_path / CLAUDE
    assert f"hooks install: wrote {path}" in capsys.readouterr().err

    compact = json.dumps(json.loads(path.read_text(encoding="utf-8")), separators=(",", ":"))
    path.write_text(compact, encoding="utf-8")
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/data") == 0
    assert path.read_text(encoding="utf-8") == compact
    assert f"hooks install: {path} unchanged" in capsys.readouterr().err

    assert _install("claude-code", tmp_path, "--data-dir", "/srv/other") == 0
    assert f"hooks install: updated {path}" in capsys.readouterr().err


def test_install_keeps_a_hook_that_only_starts_like_ours(tmp_path: Path, model: _Model) -> None:
    path = tmp_path / CLAUDE
    path.parent.mkdir()
    foreign = ["memtrunk hook recall-extra", "memtrunk-wrapper hook recall"]
    path.write_text(
        json.dumps(
            {
                "hooks": {
                    "UserPromptSubmit": [
                        {"hooks": [{"type": "command", "command": c}]} for c in foreign
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/data") == 0
    assert _commands(_settings(tmp_path), "UserPromptSubmit") == [
        *foreign,
        "memtrunk hook recall --data-dir /srv/data",
    ]


def test_install_says_that_older_data_in_the_working_directory_is_not_read(
    tmp_path: Path,
    model: _Model,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "project"
    (project / "data").mkdir(parents=True)
    (project / "data" / "memtrunk.db").write_bytes(b"")
    monkeypatch.chdir(project)
    assert _install("claude-code", tmp_path) == 0
    (line,) = (line for line in capsys.readouterr().err.splitlines() if "older hooks" in line)
    home_dir = tmp_path / "home" / ".memtrunk"
    assert str(project / "data" / "memtrunk.db") in line
    assert str(home_dir) in line
    assert f"hooks install --data-dir {project / 'data'}" in line
    assert "when no memtrunk.db exists there yet, copy memtrunk.db" in line

    assert _install("claude-code", tmp_path, "--data-dir", str(project / "data")) == 0
    assert "older hooks" not in capsys.readouterr().err
    assert _install("claude-code", tmp_path, "--dry-run") == 0
    assert "older hooks" not in capsys.readouterr().err


def test_a_copied_database_file_recalls_in_the_new_data_directory(tmp_path: Path) -> None:
    old_project, new_dir = tmp_path / "old-project", tmp_path / "new" / "data"
    old_project.mkdir()
    new_dir.mkdir(parents=True)
    event = {
        "session_id": "s1",
        "cwd": "/work/zorblax",
        "prompt": "What is the zorblaxian flumph allocator limit?",
        "last_assistant_message": "The zorblaxian flumph allocator limit is 48 megabytes.",
    }
    _run_hook_process("capture-turn", None, old_project, event)
    old_data = old_project / "data"
    database = old_data / "memtrunk.db"
    lock = database.with_name(f"{database.name}.create.lock")
    # The empty creation lock file sits next to the database and holds no data.
    assert {p.name for p in old_data.iterdir()} == {database.name, lock.name}
    assert lock.stat().st_size == 0

    shutil.copy2(database, new_dir / "memtrunk.db")
    recalled = _run_hook_process("recall", new_dir, tmp_path, event | {"session_id": "s2"})
    assert "48 megabytes" in json.loads(recalled)["additionalContext"]


def test_data_dir_wins_over_a_set_memtrunk_config_dir(tmp_path: Path) -> None:
    chosen, ignored, cwd = tmp_path / "chosen", tmp_path / "ignored", tmp_path / "cwd"
    cwd.mkdir()
    event = {"session_id": "s1", "cwd": "/work/zorblax", "prompt": "a question about quuxlarbin"}
    _run_hook_process(
        "capture-turn",
        chosen,
        cwd,
        event | {"last_assistant_message": "an answer"},
        MEMTRUNK_CONFIG_DIR=str(ignored),
    )
    assert (chosen / "memtrunk.db").is_file()
    assert not ignored.exists()


def test_claude_code_gets_its_server_in_the_project_file_and_one_note(
    tmp_path: Path, model: _Model, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"other": {"command": "other-mcp"}}}), encoding="utf-8"
    )
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/data") == 0
    servers = _settings(tmp_path, ".mcp.json")["mcpServers"]
    assert servers["other"] == {"command": "other-mcp"}
    assert servers["memtrunk"] == {
        "command": "memtrunk",
        "args": ["mcp", "--data-dir", "/srv/data"],
    }
    assert "mcpServers" not in _settings(tmp_path)
    err = capsys.readouterr().err
    assert err.count("asks you to approve the project server memtrunk") == 1
    assert str(tmp_path / ".mcp.json") in err

    assert _install("claude-code", tmp_path, "--data-dir", "/srv/other") == 0
    servers = _settings(tmp_path, ".mcp.json")["mcpServers"]
    assert servers["memtrunk"]["args"] == ["mcp", "--data-dir", "/srv/other"]
    assert list(servers) == ["other", "memtrunk"]
    capsys.readouterr()
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/other") == 0
    err = capsys.readouterr().err
    assert "asks you to approve" not in err and "unchanged" in err


def test_a_second_claude_code_install_removes_the_server_that_an_older_install_wrote(
    tmp_path: Path, model: _Model
) -> None:
    path = tmp_path / CLAUDE
    path.parent.mkdir()
    old_server = {"command": "memtrunk", "args": ["mcp", "--data-dir", "/srv/old"]}
    path.write_text(json.dumps({"mcpServers": {"memtrunk": old_server}}), encoding="utf-8")
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/data") == 0
    assert "mcpServers" not in _settings(tmp_path)

    mine = {"command": "my-wrapper", "args": ["mcp"]}
    settings = _settings(tmp_path) | {"mcpServers": {"memtrunk": mine, "other": {"command": "x"}}}
    path.write_text(json.dumps(settings), encoding="utf-8")
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/data") == 0
    assert _settings(tmp_path)["mcpServers"] == {"memtrunk": mine, "other": {"command": "x"}}

    settings["mcpServers"] = {"memtrunk": old_server, "other": {"command": "x"}}
    path.write_text(json.dumps(settings), encoding="utf-8")
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/data") == 0
    assert _settings(tmp_path)["mcpServers"] == {"other": {"command": "x"}}


def test_a_user_scope_claude_code_install_prints_the_command_and_edits_no_claude_json(
    tmp_path: Path,
    model: _Model,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert _install("claude-code", tmp_path, "--scope", "user", "--data-dir", "/srv/my data") == 0
    assert not (tmp_path / ".mcp.json").exists()
    assert not (tmp_path / ".claude.json").exists()
    assert not (tmp_path / "home" / ".claude.json").exists()
    assert "mcpServers" not in _settings(tmp_path)
    err = capsys.readouterr().err
    assert (
        "Run: claude mcp add --scope user memtrunk -- memtrunk mcp --data-dir '/srv/my data'" in err
    )


def test_the_printed_claude_mcp_add_command_quotes_an_executable_with_a_space(
    tmp_path: Path, model: _Model, capsys: pytest.CaptureFixture[str]
) -> None:
    executable = "/opt/my tools/memtrunk"
    args = ["--scope", "user", "--command", executable, "--data-dir", "/srv/d"]
    assert _install("claude-code", tmp_path, *args) == 0
    line = next(x for x in capsys.readouterr().err.splitlines() if "claude mcp add" in x)
    assert "-- '/opt/my tools/memtrunk' mcp" in line
    assert shlex.split(line.split(" -- ", 1)[1]) == [executable, "mcp", "--data-dir", "/srv/d"]


def test_a_memtrunk_server_of_the_user_in_the_project_file_stays(
    tmp_path: Path, model: _Model, capsys: pytest.CaptureFixture[str]
) -> None:
    mine = {"command": "my-wrapper", "args": ["serve"]}
    (tmp_path / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"memtrunk": mine}}), encoding="utf-8"
    )
    assert _install("claude-code", tmp_path, "--data-dir", "/srv/data") == 0
    assert _settings(tmp_path, ".mcp.json")["mcpServers"] == {"memtrunk": mine}
    err = capsys.readouterr().err
    assert err.count("the memtrunk server that is already there runs another command") == 1


@pytest.mark.parametrize("flag", ["--dry-run", "--print"])
def test_a_user_scope_preview_prints_the_claude_mcp_add_command_and_writes_nothing(
    tmp_path: Path,
    model: _Model,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert _install("claude-code", tmp_path, "--scope", "user", "--data-dir", "/srv/d", flag) == 0
    assert not any(tmp_path.iterdir())
    err = capsys.readouterr().err
    assert "Run: claude mcp add --scope user memtrunk -- memtrunk mcp --data-dir /srv/d" in err


def test_a_project_scope_preview_prints_no_approval_note(
    tmp_path: Path, model: _Model, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _install("claude-code", tmp_path, "--dry-run") == 0
    assert "asks you to approve" not in capsys.readouterr().err
