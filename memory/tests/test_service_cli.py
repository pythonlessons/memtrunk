"""``python -m memtrunk_memory``: serving, schema, service API keys and the data copy."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from memtrunk_memory import __main__ as cli
from memtrunk_memory.shared import settings
from memtrunk_memory.shared.data_migration import MigrationMismatch, MigrationRefused, TableMismatch
from tests.locomo_benchmark_support import REPOSITORY
from tests.settings_support import reset_settings_caches


OTHER_POSTGRES = "postgresql+asyncpg://u:p@elsewhere:5432/other"


def _run(*argv: str) -> int:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(list(argv))
    code = exit_info.value.code
    return 0 if code is None else int(code)


@pytest.fixture
def reserved_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    pair = (8, hashlib.sha256(b"reserved").hexdigest())
    monkeypatch.setattr(settings, "RESERVED_DATABASE_PREFIXES", (pair,))


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    file = tmp_path / "memory.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
    reset_settings_caches()
    return file


def test_db_upgrade_builds_the_schema_and_current_names_it(
    database: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run("db", "upgrade") == 0
    assert "memory: create_all (SQLite)" in capsys.readouterr().out
    with sqlite3.connect(database) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master")}
    assert {"session_memory", "memory_service_api_key"} <= tables
    assert _run("db", "current") == 0
    assert "memory: create_all (SQLite)" in capsys.readouterr().out


def test_keys_create_prints_the_key_once_on_stdout_and_never_lists_it(
    database: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run("db", "upgrade")
    capsys.readouterr()
    assert _run("keys", "create", "--user-id", "user-1", "--name", "laptop", "--scope", "mcp") == 0
    created = capsys.readouterr()
    key = created.out.strip()
    assert key.startswith("mk_") and "\n" not in key
    assert "shown once" in created.err and key not in created.err
    assert _run("keys", "list") == 0
    listing = capsys.readouterr().out
    assert key not in listing
    assert "user-1" in listing and "laptop" in listing and "mcp" in listing and key[:11] in listing
    assert "active" in listing and "last used never" in listing


def test_keys_revoke_marks_the_key_and_a_second_revoke_fails(
    database: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run("db", "upgrade")
    _run("keys", "create", "--user-id", "u")
    capsys.readouterr()
    assert _run("keys", "revoke", "1") == 0
    assert "key 1 revoked" in capsys.readouterr().out
    assert _run("keys", "revoke", "1") == 1
    assert "already revoked" in capsys.readouterr().err
    _run("keys", "list")
    assert "revoked 20" in capsys.readouterr().out


def test_keys_create_refuses_an_unknown_scope_and_an_empty_user(
    database: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run("db", "upgrade")
    assert _run("keys", "create", "--user-id", "u", "--scope", "admin") == 2
    capsys.readouterr()
    assert _run("keys", "create", "--user-id", " ") == 1
    assert "user_id must not be empty" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("env", "port"),
    [
        ({}, 8084),
        ({"MEMORY_SERVICE_PORT": "9000"}, 9000),
        ({"PORT": "7000"}, 7000),
        ({"PORT": "7000", "MEMORY_SERVICE_PORT": "9000"}, 9000),
    ],
)
def test_serving_starts_one_uvicorn_worker_from_the_app_factory(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], port: int
) -> None:
    for name in ("PORT", "MEMORY_SERVICE_PORT", "HOST", "WEB_CONCURRENCY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    reset_settings_caches()
    run = MagicMock()
    monkeypatch.setattr(cli.uvicorn, "run", run)
    monkeypatch.setattr(cli, "configure_logging", lambda: None)
    cli.main([])
    args, kwargs = run.call_args
    assert args == ("memtrunk_memory.app:create_app",)
    assert kwargs["factory"] is True and kwargs["workers"] == 1
    assert kwargs["host"] == "127.0.0.1" and kwargs["port"] == port


@pytest.mark.parametrize(
    ("argv", "env_host", "host"),
    [
        ([], None, "127.0.0.1"),
        ([], "0.0.0.0", "0.0.0.0"),
        ([], "", "127.0.0.1"),
        (["mcp", "--http"], None, "127.0.0.1"),
        (["mcp", "--http"], "0.0.0.0", "0.0.0.0"),
        (["mcp", "--http", "--host", "192.0.2.1"], "0.0.0.0", "192.0.2.1"),
    ],
)
def test_serving_binds_loopback_unless_host_or_the_host_option_says_otherwise(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], env_host: str | None, host: str
) -> None:
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    monkeypatch.delenv("HOST", raising=False)
    if env_host is not None:
        monkeypatch.setenv("HOST", env_host)
    reset_settings_caches()
    run = MagicMock()
    monkeypatch.setattr(cli.uvicorn, "run", run)
    monkeypatch.setattr(cli, "configure_logging", lambda: None)
    monkeypatch.setattr(cli.hooks_cli, "settings_problem", lambda: None)
    cli.main(argv)
    assert run.call_args.kwargs["host"] == host


_COMPOSE = REPOSITORY / "docker-compose.yml"
_DOCKERFILES = {
    "memory": REPOSITORY / "memory" / "Dockerfile",
    "embedder": REPOSITORY / "embedder" / "Dockerfile",
}
_SERVICES = {"memtrunk-memory": 8084, "memtrunk-embedder": 8082}


def _compose_service(name: str) -> str:
    if not _COMPOSE.is_file():
        pytest.skip("docker-compose.yml ships beside memory/, not in it")
    match = re.search(
        rf"^  {name}:\n((?:    .*\n|\n)+)", _COMPOSE.read_text(encoding="utf-8"), re.M
    )
    assert match, f"docker-compose.yml has no service {name}"
    return match.group(1)


@pytest.mark.parametrize("service", _SERVICES)
def test_compose_binds_all_interfaces_inside_the_container(service: str) -> None:
    assert re.search(r"^      HOST: 0\.0\.0\.0$", _compose_service(service), re.M)


@pytest.mark.parametrize("image", _DOCKERFILES)
def test_the_image_binds_all_interfaces_inside_the_container(image: str) -> None:
    if not (dockerfile := _DOCKERFILES[image]).is_file():
        pytest.skip(f"{image}/Dockerfile ships beside memory/, not in it")
    assert re.search(r"^ENV HOST=0\.0\.0\.0\b", dockerfile.read_text(encoding="utf-8"), re.M)


def test_compose_publishes_the_memory_port_on_loopback_unless_the_variable_opens_it() -> None:
    mapping = r'"\$\{MEMTRUNK_PUBLISH_ADDRESS:-127\.0\.0\.1\}:\$\{\w+:-8084\}:8084"'
    assert re.search(rf"^      - {mapping}$", _compose_service("memtrunk-memory"), re.M)


def test_compose_publishes_the_embedder_port_on_loopback_only() -> None:
    embedder = _compose_service("memtrunk-embedder")
    assert re.search(r'^      - "127\.0\.0\.1:\$\{\w+:-8082\}:8082"$', embedder, re.M)
    assert "MEMTRUNK_PUBLISH_ADDRESS" not in embedder


def test_compose_allows_a_long_first_model_load() -> None:
    embedder = _compose_service("memtrunk-embedder")
    assert (period := re.search(r"^      start_period: (\d+)s$", embedder, re.M))
    assert int(period[1]) >= 600
    page = (REPOSITORY / "docs" / "self-hosting.md").read_text(encoding="utf-8")
    assert "Compose allows about 10 minutes" in " ".join(page.split())


def test_the_embedder_image_and_compose_allow_the_same_start_period() -> None:
    if not (dockerfile := _DOCKERFILES["embedder"]).is_file():
        pytest.skip("embedder/Dockerfile ships beside memory/, not in it")
    compose = _compose_service("memtrunk-embedder")
    assert (allowed := re.search(r"^      start_period: (\d+)s$", compose, re.M))
    healthcheck = r"^HEALTHCHECK .*--start-period=(\d+)s\b"
    image = re.findall(healthcheck, dockerfile.read_text(encoding="utf-8"), re.M)
    assert image == [allowed[1]]


def test_serving_refuses_more_than_one_worker(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("WEB_CONCURRENCY", "4")
    run = MagicMock()
    monkeypatch.setattr(cli.uvicorn, "run", run)
    assert _run() == 1
    assert "WEB_CONCURRENCY=4" in capsys.readouterr().err
    run.assert_not_called()


def test_the_service_log_goes_to_stderr_without_propagating() -> None:
    import logging

    logger = logging.getLogger("memtrunk_memory")
    before = list(logger.handlers), logger.propagate
    logger.handlers.clear()
    try:
        cli.configure_logging()
        cli.configure_logging()
        assert len(logger.handlers) == 1 and logger.propagate is False
    finally:
        logger.handlers[:], logger.propagate = before[0], before[1]


def _source(tmp_path: Path, head: str | None) -> str:
    file = tmp_path / "gateway.db"
    with sqlite3.connect(file) as connection:
        if head is not None:
            connection.execute("CREATE TABLE alembic_version (version_num VARCHAR(32))")
            connection.execute("INSERT INTO alembic_version VALUES (?)", (head,))
    return f"sqlite+aiosqlite:///{file}"


def test_migrate_dry_run_defaults_the_source_head_to_what_the_source_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dry_run = AsyncMock(return_value=[])
    monkeypatch.setattr(cli, "dry_run_memory_data_migration", dry_run)
    source = _source(tmp_path, "abc123")
    assert (
        _run(
            "migrate-from-gateway",
            "--source-url",
            source,
            "--target-url",
            "sqlite+aiosqlite:///t.db",
        )
        == 0
    )
    dry_run.assert_awaited_once_with(source, "sqlite+aiosqlite:///t.db", source_head="abc123")
    assert "dry run: nothing was written" in capsys.readouterr().out


def test_migrate_takes_an_explicit_source_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verify = AsyncMock(return_value=["t"])
    monkeypatch.setattr(cli, "verify_memory_data_migration", verify)
    source = _source(tmp_path, None)
    code = _run(
        "migrate-from-gateway",
        "--verify",
        "--source-url",
        source,
        "--source-head",
        "rev9",
        "--target-url",
        "sqlite+aiosqlite:///t.db",
    )
    assert code == 0
    verify.assert_awaited_once_with(source, "sqlite+aiosqlite:///t.db", source_head="rev9")


def test_migrate_apply_needs_a_confirmation_and_refuses_without_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    apply = AsyncMock()
    monkeypatch.setattr(cli, "apply_memory_data_migration", apply)
    argv = [
        "migrate-from-gateway",
        "--apply",
        "--source-url",
        _source(tmp_path, "r"),
        "--target-url",
        "sqlite+aiosqlite:///target.db",
    ]
    assert _run(*argv) == 3
    assert "pass --yes" in capsys.readouterr().err
    apply.assert_not_called()
    apply.return_value = type(
        "Record", (), {"tables": {"a": 1}, "verified_at": "2026-01-02T03:04:05.000Z"}
    )()
    assert _run(*argv, "--yes") == 0
    apply.assert_awaited_once()


def _gateway_source(tmp_path: Path, *, with_settings: bool) -> tuple[str, Path]:
    file = tmp_path / "gateway-marker.db"
    with sqlite3.connect(file) as connection:
        if with_settings:
            connection.execute("CREATE TABLE server_setting (key TEXT PRIMARY KEY, value JSON)")
            connection.execute("INSERT INTO server_setting VALUES ('other', '1')")
    return f"sqlite+aiosqlite:///{file}", file


def test_apply_marks_a_source_that_has_a_server_setting_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, file = _gateway_source(tmp_path, with_settings=True)
    record = type("Record", (), {"tables": {"a": 1}, "verified_at": "2026-01-02T03:04:05.000Z"})()
    monkeypatch.setattr(cli, "apply_memory_data_migration", AsyncMock(return_value=record))
    argv = [
        "migrate-from-gateway",
        "--apply",
        "--yes",
        "--source-url",
        source,
        "--source-head",
        "r",
    ]
    assert _run(*argv, "--target-url", "sqlite+aiosqlite:///target.db") == 0
    record = type("Record", (), {"tables": {"a": 1}, "verified_at": "2026-02-03T00:00:00.000Z"})()
    monkeypatch.setattr(cli, "apply_memory_data_migration", AsyncMock(return_value=record))
    assert _run(*argv, "--target-url", "sqlite+aiosqlite:///target.db") == 0
    with sqlite3.connect(file) as connection:
        rows = dict(connection.execute("SELECT key, value FROM server_setting"))
    assert rows == {"other": 1, "memoryDataMigrationVerifiedAt": '"2026-02-03T00:00:00.000Z"'}


def test_apply_leaves_a_source_without_a_server_setting_table_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, file = _gateway_source(tmp_path, with_settings=False)
    record = type("Record", (), {"tables": {"a": 1}, "verified_at": "2026-01-02T03:04:05.000Z"})()
    monkeypatch.setattr(cli, "apply_memory_data_migration", AsyncMock(return_value=record))
    argv = [
        "migrate-from-gateway",
        "--apply",
        "--yes",
        "--source-url",
        source,
        "--source-head",
        "r",
        "--target-url",
        "sqlite+aiosqlite:///target.db",
    ]
    assert _run(*argv) == 0
    with sqlite3.connect(file) as connection:
        assert connection.execute("SELECT name FROM sqlite_master").fetchall() == []


@pytest.mark.parametrize("flag", ["--source-url", "--target-url"])
@pytest.mark.parametrize("database_name", ["reserved", "reserved_dev", "reserved_memory"])
@pytest.mark.usefixtures("reserved_prefix")
def test_a_reserved_database_is_refused_before_any_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str, database_name: str
) -> None:
    """The source's revision is read from the source database, so the refusal has to come first."""
    connect = MagicMock(side_effect=AssertionError("connected to a refused database"))
    monkeypatch.setattr(cli, "create_async_engine", connect)
    other = "--target-url" if flag == "--source-url" else "--source-url"
    other_url = "sqlite+aiosqlite:///other.db"
    refused = f"postgresql+asyncpg://u:p@localhost:5432/{database_name}"
    assert _run("migrate-from-gateway", flag, refused, other, other_url) == 3
    connect.assert_not_called()


@pytest.mark.parametrize("flag", ["--source-url", "--target-url"])
@pytest.mark.parametrize(
    "tail",
    [
        "safe?database=reserved_dev",
        "safe?dbname=reserved",
        "?dsn=postgresql://h/reserved",
        "?user=reserved",
    ],
)
@pytest.mark.usefixtures("reserved_prefix")
def test_a_reserved_name_in_a_url_query_is_refused_before_any_connection(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flag: str, tail: str
) -> None:
    connect = MagicMock(side_effect=AssertionError("connected to a refused database"))
    monkeypatch.setattr(cli, "create_async_engine", connect)
    other = "--target-url" if flag == "--source-url" else "--source-url"
    refused = f"postgresql+asyncpg://u:p@localhost:5432/{tail}"
    assert _run("migrate-from-gateway", flag, refused, other, OTHER_POSTGRES) == 3
    assert "reserved and off-limits" in capsys.readouterr().err
    connect.assert_not_called()


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (MigrationRefused("no"), 3),
        (MigrationMismatch([TableMismatch("t", 1, 2, "a", "b", None)]), 2),
    ],
)
def test_migrate_maps_refusals_and_mismatches_to_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, code: int
) -> None:
    monkeypatch.setattr(cli, "dry_run_memory_data_migration", AsyncMock(side_effect=error))
    argv = [
        "migrate-from-gateway",
        "--source-url",
        _source(tmp_path, "r"),
        "--target-url",
        "sqlite+aiosqlite:///t.db",
    ]
    assert _run(*argv) == code


def test_migrate_without_a_source_says_so(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("DATABASE_URL", "DATABASE_DIRECT_URL"):
        monkeypatch.delenv(name, raising=False)
    reset_settings_caches()
    assert _run("migrate-from-gateway") == 1
    assert "pass --source-url" in capsys.readouterr().err


@pytest.mark.usefixtures("reserved_prefix")
def test_migrate_never_names_a_reserved_database(tmp_path: Path) -> None:
    code = _run(
        "migrate-from-gateway",
        "--source-url",
        "postgresql+asyncpg://u:p@h/reserved_dev",
        "--target-url",
        "sqlite+aiosqlite:///t.db",
        "--source-head",
        "r",
    )
    assert code == 3
