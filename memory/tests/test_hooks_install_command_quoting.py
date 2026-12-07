"""``memtrunk hooks install --command`` writes an executable path that a shell reads as one word."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory import __main__ as cli
from memtrunk_memory import hooks_cli
from tests.settings_support import reset_settings_caches

CLAUDE = ".claude/settings.json"
GEMINI = ".gemini/settings.json"
_STUB = '#!/bin/sh\nprintf \'%s\\n\' "$@" > "$STUB_RECORD"\n'


@pytest.fixture(autouse=True)
def _no_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    reset_settings_caches()


def _stub_executable(tmp_path: Path) -> Path:
    path = tmp_path / "my tools" / "it's memtrunk"
    path.parent.mkdir()
    path.write_text(_STUB)
    path.chmod(0o755)
    return path


def _install(client: str, target: Path, executable: str, data_dir: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(
            [
                *("hooks", "install", "--client", client, "--target-dir", str(target)),
                *("--command", executable, "--data-dir", str(data_dir)),
            ]
        )
    assert exit_info.value.code in (0, None)


def _commands(target: Path, relative: str) -> list[str]:
    settings = json.loads((target / relative).read_text(encoding="utf-8"))
    return [
        h["command"] for groups in settings["hooks"].values() for g in groups for h in g["hooks"]
    ]


@pytest.mark.parametrize(("client", "relative"), [("claude-code", CLAUDE), ("gemini", GEMINI)])
def test_every_written_hook_command_runs_in_a_shell(
    tmp_path: Path, client: str, relative: str
) -> None:
    stub = _stub_executable(tmp_path)
    data_dir = tmp_path / "data dir"
    target = tmp_path / "target"
    _install(client, target, str(stub), data_dir)
    commands = _commands(target, relative)
    assert len(commands) == 3
    for command in commands:
        record = tmp_path / "record.txt"
        record.unlink(missing_ok=True)
        done = subprocess.run(
            command,
            shell=True,  # noqa: S602 - the test runs the written command as a client does
            executable="/bin/sh",
            env={"STUB_RECORD": str(record)},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        hook_name, *rest = record.read_text().splitlines()[1:]
        assert hook_name in {"recall", "capture-turn", "consolidate"}
        assert rest == ["--data-dir", str(data_dir)]


def test_a_tilde_in_the_command_expands_before_it_is_quoted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home dir"
    (home / "bin").mkdir(parents=True)
    stub = home / "bin" / "memtrunk"
    stub.write_text(_STUB)
    stub.chmod(0o755)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MEMTRUNK_TEST_DIR", "not-expanded")
    target = tmp_path / "target"
    _install("claude-code", target, "~/bin/memtrunk", tmp_path / "data")
    record = tmp_path / "record.txt"
    for command in _commands(target, CLAUDE):
        assert command.startswith(f"'{stub}' hook ")
        done = subprocess.run(
            command,
            shell=True,  # noqa: S602 - the test runs the written command as a client does
            executable="/bin/sh",
            env={"STUB_RECORD": str(record)},
            capture_output=True,
            timeout=30,
            check=False,
        )
        assert done.returncode == 0
    _install("claude-code", target, "$MEMTRUNK_TEST_DIR/memtrunk", tmp_path / "data")
    assert any("'$MEMTRUNK_TEST_DIR/memtrunk' hook " in c for c in _commands(target, CLAUDE))


def test_a_plain_command_name_stays_unquoted() -> None:
    install = hooks_cli._Install("memtrunk", "/data")
    assert install.hook("recall") == "memtrunk hook recall --data-dir /data"


def test_a_second_install_updates_the_quoted_commands_in_place(tmp_path: Path) -> None:
    stub = _stub_executable(tmp_path)
    target = tmp_path / "target"
    _install("claude-code", target, str(stub), tmp_path / "first")
    _install("claude-code", target, str(stub), tmp_path / "second")
    commands = _commands(target, CLAUDE)
    assert len(commands) == 3
    assert all(str(tmp_path / "second") in command for command in commands)


def test_a_second_install_replaces_commands_that_an_older_install_wrote_unquoted(
    tmp_path: Path,
) -> None:
    executable = str(tmp_path / "my tools" / "memtrunk")
    old = {
        "hooks": {
            "UserPromptSubmit": [
                {
                    "hooks": [
                        {"type": "command", "command": f"{executable} hook recall --data-dir /old"}
                    ]
                }
            ],
            "Stop": [
                {"hooks": [{"type": "command", "command": f"{executable} hook capture-turn"}]},
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": f"{executable} hook consolidate --data-dir /old",
                        }
                    ]
                },
            ],
        }
    }
    target = tmp_path / "target"
    (target / ".claude").mkdir(parents=True)
    (target / CLAUDE).write_text(json.dumps(old))
    _install("claude-code", target, executable, tmp_path / "new")
    commands = _commands(target, CLAUDE)
    assert len(commands) == 3
    assert all(command.startswith(f"'{executable}' hook ") for command in commands)


def test_the_model_fetch_hint_quotes_the_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*_args: Any) -> Path:
        raise OSError("offline")

    monkeypatch.setattr(hooks_cli, "local_engine_provider", lambda: "local")
    monkeypatch.setattr(hooks_cli, "ensure_model", fail)
    hooks_cli._fetch_model_for_install("/opt/my tools/memtrunk")
    assert "Run `'/opt/my tools/memtrunk' model fetch`" in capsys.readouterr().err
