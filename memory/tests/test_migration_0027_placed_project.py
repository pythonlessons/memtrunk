"""Tests of revision 0027_placed_project with no server, and of a SQLite file of the last release.

A fake ``op`` records the calls that the revision makes. The live proof (the columns on filled
tables of a real server) is in keep_place_pg_cases.py.
"""

from __future__ import annotations

import importlib.util
import sqlite3
from contextlib import closing
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import sqlalchemy as sa
from alembic.script import ScriptDirectory

from memtrunk_memory.shared import data_migration
from memtrunk_memory.shared.models import MemoryCaptureTurn, SessionMemory, SessionMemoryArchive
from memtrunk_memory.shared.platform import migrations

_REVISION = "0027_placed_project"
_PARENT_REVISION = "0026_consolidation_job_revive"
_MODELS = (MemoryCaptureTurn, SessionMemory, SessionMemoryArchive)
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / f"{_REVISION}.py"
)


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_mig_0027_placed_project", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Recorder:
    def __init__(self, dialect: str = "postgresql") -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self._bind = type("Bind", (), {"dialect": type("Dialect", (), {"name": dialect})()})()

    def get_bind(self) -> Any:
        return self._bind

    def __getattr__(self, name: str) -> Any:
        def record(*args: Any, **kwargs: Any) -> None:
            self.calls.append((name, args, kwargs))

        return record


def _run(direction: str, dialect: str = "postgresql") -> list[tuple[str, tuple[Any, ...], dict]]:
    module = _load_migration()
    recorder = _Recorder(dialect)
    module.__dict__["op"] = recorder
    getattr(module, direction)()
    return recorder.calls


def test_the_revision_follows_the_revive_columns_and_is_the_only_head() -> None:
    script_dir = ScriptDirectory.from_config(migrations.make_memory_alembic_config())
    script = script_dir.get_revision(_REVISION)
    assert script is not None
    assert script.down_revision == _PARENT_REVISION
    assert script_dir.get_heads() == [_REVISION]
    assert len(_REVISION) <= 32


def test_upgrade_adds_the_column_of_each_model_under_a_lock_timeout() -> None:
    calls = _run("upgrade")

    assert [name for name, _args, _kwargs in calls] == [
        "execute",
        "add_column",
        "add_column",
        "add_column",
        "execute",
    ]
    assert calls[0][1] == ("SET LOCAL lock_timeout = '3s'",)
    for (_name, (table, column), kwargs), model in zip(calls[1:4], _MODELS, strict=True):
        expected = model.__table__.c["placedProject"]
        assert (table, column.name, kwargs) == (
            model.__tablename__,
            "placedProject",
            {"if_not_exists": True},
        )
        assert column.nullable and expected.nullable and column.server_default is None
        assert type(column.type) is type(expected.type)


def test_downgrade_drops_the_three_columns() -> None:
    drops = [args for name, args, _kwargs in _run("downgrade") if name == "drop_column"]
    assert drops == [(model.__tablename__, "placedProject") for model in _MODELS]


def test_upgrade_refuses_a_database_other_than_postgresql() -> None:
    with pytest.raises(RuntimeError, match="PostgreSQL-only"):
        _run("upgrade", dialect="sqlite")


@pytest.mark.parametrize("model", [MemoryCaptureTurn, SessionMemory])
def test_the_data_copy_does_not_read_the_new_column(model: Any) -> None:
    table = model.__table__
    assert isinstance(table, sa.Table)
    assert "placedProject" not in data_migration._copy_columns(table)


def _columns(database: Path, table: str) -> set[str]:
    with closing(sqlite3.connect(database)) as conn:
        return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def test_a_sqlite_file_of_the_last_release_gets_the_column_at_its_start(tmp_path) -> None:
    database = tmp_path / "memory.db"
    url = f"sqlite+aiosqlite:///{database}"
    migrations._create_sqlite_schema(url)
    with closing(sqlite3.connect(database)) as conn, conn:
        for model in _MODELS:
            conn.execute(f'ALTER TABLE {model.__tablename__} DROP COLUMN "placedProject"')
        conn.execute(
            'INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier) '
            "VALUES ('u', 'n', 'user', 'kept', 'n', 'working')"
        )

    migrations._create_sqlite_schema(url)

    for model in _MODELS:
        assert "placedProject" in _columns(database, model.__tablename__)
    with closing(sqlite3.connect(database)) as conn:
        rows = conn.execute('SELECT content, "placedProject" FROM session_memory').fetchall()
    assert rows == [("kept", None)]
