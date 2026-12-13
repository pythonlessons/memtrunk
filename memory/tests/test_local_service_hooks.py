"""The hook side of the warm local service: the setting and its kill switch, when a hook starts the
service, ``memtrunk status`` and ``memtrunk service stop``."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from memtrunk_memory import __main__ as cli
from memtrunk_memory import hooks_cli
from memtrunk_memory import local_service_client as client
from memtrunk_memory.shared.platform.migrations import run_memory_migrations_upgrade_head
from memtrunk_memory.shared.settings import MemorySettings, get_memory_settings
from tests.local_service_support import (
    STUB_ENV,
    attach,
    capture,
    describe_service_absence,
    is_enriched,
    patient_client,
    recall,
    service_env,
    service_state,
    services_of,
    start_service,
    wait_for,
)
from tests.settings_support import reset_settings_caches

SETTING = "MEMORY_LOCAL_SERVICE_IDLE_MINUTES"
HANG_GUARD_SEC = 100.0


@pytest.fixture(autouse=True)
def _patient_client(monkeypatch: pytest.MonkeyPatch) -> None:
    patient_client(monkeypatch)


def _run(*argv: str) -> int:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(list(argv))
    code = exit_info.value.code
    return 0 if code is None else int(code)


@pytest.fixture
def stub_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in STUB_ENV.items():
        monkeypatch.setenv(name, value)
    for name in ("MEMORY_DATABASE_URL", "MEMORY_DATABASE_DIRECT_URL", "DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    for name in ("MEMTRUNK_MEMORY_URL", "MEMTRUNK_MEMORY_KEY", "MEMTRUNK_USER_ID"):
        monkeypatch.delenv(name, raising=False)
    reset_settings_caches()


# ─── the setting ────────────────────────────────────────────────────────────


def test_the_service_is_on_by_default_with_thirty_idle_minutes() -> None:
    assert MemorySettings.model_fields["memory_local_service_idle_minutes"].default == 30.0


@pytest.mark.parametrize(
    ("value", "expected"), [("", 30.0), ("0", 0.0), ("0.5", 0.5), ("45", 45.0)]
)
def test_the_setting_reads_the_environment_and_a_blank_value_counts_as_unset(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: float
) -> None:
    monkeypatch.setenv(SETTING, value)
    reset_settings_caches()
    settings = get_memory_settings()
    assert settings.memory_local_service_idle_minutes == expected
    assert ("memory_local_service_idle_minutes" in settings.model_fields_set) is (value != "")


@pytest.mark.parametrize("value", ["-1", "soon", "nan"])
def test_a_bad_value_is_a_settings_error(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(SETTING, value)
    reset_settings_caches()
    with pytest.raises(ValidationError):
        get_memory_settings()


# ─── when a hook starts the service ─────────────────────────────────────────


class _Started:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def __call__(self, data_dir: Any, user_id: str, environ: Any = None) -> bool:
        self.calls.append((Path(data_dir), user_id))
        return True


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> _Started:
    recorder = _Started()
    monkeypatch.setattr(client, "start_in_background", recorder)
    return recorder


@pytest.fixture
def eligible(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stub_engine: None) -> Path:
    monkeypatch.setenv(SETTING, "30")
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(hooks_cli, "local_engine_provider", lambda _settings: "local")
    monkeypatch.setattr(hooks_cli, "_local_model_installed", lambda _settings: True)
    reset_settings_caches()
    return tmp_path


def _hook_args(command: str, *extra: str) -> Any:
    return cli._parser().parse_args(["hook", command, *extra])


@pytest.mark.parametrize("command", ["recall", "capture-turn"])
def test_a_hook_starts_the_service_for_the_user_and_data_directory(
    eligible: Path, started: _Started, command: str
) -> None:
    hooks_cli._start_warm_service(_hook_args(command, "--user-id", "someone"))
    assert started.calls == [(eligible, "someone")]


@pytest.mark.parametrize(
    "case",
    ["consolidate", "url", "idle-zero", "database", "provider", "model", "windows", "bad-setting"],
)
def test_a_hook_that_cannot_use_the_service_does_not_start_one(
    eligible: Path, started: _Started, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    command, extra = "recall", []
    match case:
        case "consolidate":
            command = "consolidate"
        case "url":
            extra = ["--url", "http://memory.example"]
        case "idle-zero":
            monkeypatch.setenv(SETTING, "0")
        case "database":
            monkeypatch.setenv("MEMORY_DATABASE_URL", "postgresql://u@h/db")
        case "provider":
            monkeypatch.setattr(hooks_cli, "local_engine_provider", lambda _settings: "remote")
        case "model":
            monkeypatch.setattr(hooks_cli, "_local_model_installed", lambda _settings: False)
        case "windows":
            monkeypatch.setattr(sys, "platform", "win32")
        case "bad-setting":
            monkeypatch.setenv(SETTING, "-4")
    reset_settings_caches()
    hooks_cli._start_warm_service(_hook_args(command, *extra))
    assert started.calls == []


def test_a_failure_to_start_the_service_never_reaches_the_hook(
    eligible: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(*_args: Any, **_kwargs: Any) -> bool:
        raise OSError("no fork")

    monkeypatch.setattr(client, "start_in_background", explode)
    hooks_cli._start_warm_service(_hook_args("recall"))


def test_the_start_runs_before_the_in_process_hook_and_the_hook_still_runs(
    eligible: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    monkeypatch.setattr(client, "start_in_background", lambda *_a, **_k: events.append("start"))

    async def hook(_args: Any, _data: Any) -> None:
        events.append("hook")

    monkeypatch.setattr(hooks_cli, "_run_hook_within_budget", hook)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"prompt": "hello there"})))
    assert hooks_cli.run_hook(_hook_args("recall")) == 0
    assert events == ["start", "hook"]


def test_with_the_value_zero_a_hook_touches_no_service_code_and_creates_no_file(
    tmp_path: Path, stub_engine: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kill switch: the call sequence and the files are those of a build without the service."""
    monkeypatch.setenv(SETTING, "0")
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(hooks_cli, "local_engine_provider", lambda _settings: "local")
    monkeypatch.setattr(hooks_cli, "_local_model_installed", lambda _settings: True)
    reset_settings_caches()
    touched: list[str] = []
    for name in ("start_in_background", "describe", "stop", "hello", "status", "_start", "_spawn"):
        monkeypatch.setattr(
            client, name, lambda *_a, _name=name, **_k: touched.append(_name) or None
        )
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda *_a, **_k: touched.append("Popen"),  # type: ignore[arg-type]
    )
    order: list[str] = []

    async def hook(_args: Any, _data: Any) -> None:
        order.append("hook")

    monkeypatch.setattr(hooks_cli, "_run_hook_within_budget", hook)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"prompt": "hello there"})))
    assert hooks_cli.run_hook(_hook_args("recall")) == 0
    assert order == ["hook"]
    assert touched == []
    assert not (tmp_path / "service").exists()
    assert list(tmp_path.iterdir()) == []


# ─── status and stop ────────────────────────────────────────────────────────


def test_the_status_lines_name_the_state_of_the_service() -> None:
    assert hooks_cli._service_lines({"state": "not running"}) == ["service: not running"]
    assert hooks_cli._service_lines({"state": "off", "reason": "because"}) == [
        "service: off, because"
    ]
    running = {
        "state": "running",
        "pid": 42,
        "version": "1.2.3",
        "uptimeSeconds": 3725,
        "idleLeftSeconds": 1500,
        "residentBytes": 587_300_000,
    }
    assert hooks_cli._service_lines(running) == [
        "service: running",
        "servicePid: 42",
        "serviceVersion: 1.2.3",
        "serviceUptime: 1h 2m 5s",
        "serviceIdleLeft: 25m",
        "serviceMemory: 587 MB",
    ]
    assert hooks_cli._service_lines(running | {"residentBytes": None})[-1] == (
        "serviceMemory: unknown"
    )


def test_status_shows_a_running_service_and_the_off_switch(
    data_dir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    running = start_service(data_dir)
    capture(running, "The pelican keeps a lighthouse ledger")
    for name in ("MEMORY_DATABASE_URL", "MEMTRUNK_MEMORY_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(SETTING, "30")
    reset_settings_caches()
    assert _run("status", "--data-dir", str(data_dir)) == 0
    shown = capsys.readouterr().out
    assert "service: running" in shown
    assert running.process is not None
    assert f"servicePid: {running.process.pid}" in shown
    assert "serviceMemory: " in shown and "serviceIdleLeft: " in shown
    assert _run("status", "--data-dir", str(data_dir), "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["localService"]["state"] == "running"
    assert payload["localService"]["version"]
    monkeypatch.setenv(SETTING, "0")
    reset_settings_caches()
    assert _run("status", "--data-dir", str(data_dir)) == 0
    assert "service: off, MEMORY_LOCAL_SERVICE_IDLE_MINUTES is 0" in capsys.readouterr().out


def test_a_database_variable_of_the_test_process_does_not_move_the_database_of_the_service(
    data_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leaked = tmp_path / "leaked.db"
    for name in ("MEMORY_DATABASE_URL", "MEMORY_DATABASE_DIRECT_URL"):
        monkeypatch.setenv(name, f"sqlite+aiosqlite:///{leaked}")
    running = start_service(data_dir)
    for name in ("MEMORY_DATABASE_URL", "MEMORY_DATABASE_DIRECT_URL", "MEMTRUNK_MEMORY_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(SETTING, "30")
    reset_settings_caches()
    assert running.process is not None and running.process.poll() is None
    assert (data_dir / "memtrunk.db").exists() and not leaked.exists()
    assert _run("status", "--data-dir", str(data_dir)) == 0
    assert "service: running" in capsys.readouterr().out


def test_status_without_a_service_says_so_and_creates_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in STUB_ENV:
        monkeypatch.setenv(name, STUB_ENV[name])
    monkeypatch.setenv(SETTING, "30")
    reset_settings_caches()
    data = tmp_path / "d"
    data.mkdir()
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"session_id": "s", "prompt": "hi"})))
    assert _run("hook", "capture-turn", "--data-dir", str(data)) == 0
    capsys.readouterr()
    before = sorted(path.name for path in data.iterdir())
    assert _run("status", "--data-dir", str(data)) == 0
    assert "service: not running" in capsys.readouterr().out
    assert sorted(path.name for path in data.iterdir()) == before


def test_service_stop_stops_the_service_and_then_reports_none(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    running = start_service(data_dir)
    assert _run("service", "stop", "--data-dir", str(data_dir)) == 0
    assert capsys.readouterr().out.strip() == "service: stopped"
    assert wait_for(lambda: running.process is not None and running.process.poll() is not None)
    assert services_of(str(data_dir)) == []
    assert _run("service", "stop", "--data-dir", str(data_dir)) == 0
    assert capsys.readouterr().out.strip() == "service: not running"


def test_service_stop_asks_services_of_every_version_to_leave(data_dir: Path) -> None:
    running = start_service(data_dir)
    paths = running.paths
    assert client.stop(data_dir) == "stopped"
    assert client.hello(paths) is None
    assert client.stop(data_dir) == "not running"


def test_the_service_command_needs_a_subcommand() -> None:
    assert _hook_args("recall").hook_command == "recall"
    with pytest.raises(SystemExit):
        cli.main(["service"])


def test_a_hook_that_starts_the_service_for_real_leaves_one_service_that_answers(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, stub_engine: None
) -> None:
    """End to end through the hook. The provider is stubbed to ``local`` in this process only.

    The spawned service runs the fake provider from its environment. The wait follows what the
    service does. It answers ``service/hello``, or it stops and frees its lock. The test creates
    the store first. A hook and a service that both create a missing SQLite store at once can lose
    a race, and the loser ends the service. That race is not the subject here. No test covers a
    hook and a service that create a missing store at once. The race is still open in the product.
    ``HANG_GUARD_SEC`` only ends a hang. A failure names the state, the log and the host.
    """
    monkeypatch.setenv(SETTING, "30")
    monkeypatch.setenv("PYTHONPATH", service_env()["PYTHONPATH"])
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(data_dir))
    reset_settings_caches()
    run_memory_migrations_upgrade_head()
    monkeypatch.setattr(hooks_cli, "local_engine_provider", lambda _settings: "local")
    monkeypatch.setattr(hooks_cli, "_local_model_installed", lambda _settings: True)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"session_id": "s", "prompt": "hi"})))
    assert _run("hook", "capture-turn", "--data-dir", str(data_dir)) == 0
    paths = client.ServicePaths.of(data_dir)
    started = time.monotonic()
    wait_for(lambda: service_state(paths) != "starting", HANG_GUARD_SEC)
    state = service_state(paths)
    waited = time.monotonic() - started
    assert state == "answering", describe_service_absence(paths, data_dir, state, waited)
    handle = attach(data_dir, service_env())
    assert client.hello(paths)["fingerprint"] == handle.fingerprint  # type: ignore[index]
    capture(handle, "A pelican keeps a lighthouse ledger")
    assert wait_for(partial(is_enriched, data_dir, "pelican"), 60)
    assert "pelican" in recall(handle, "pelican lighthouse")
    assert len(services_of(str(data_dir))) == 1
