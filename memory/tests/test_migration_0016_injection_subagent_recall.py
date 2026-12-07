"""DB-free tests of revision 0016_injection_subagent_recall.

A fake ``op`` records the calls that the revision makes. The live proof (the columns on a real
server, existing rows reading NULL, the round trip) is in test_migration_revisions_pg.py.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import sqlalchemy as sa
from alembic.script import ScriptDirectory

from memtrunk_memory.shared.models import MemoryInjectionEvent
from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

_REVISION = "0016_injection_subagent_recall"
_PARENT_REVISION = "0015_session_memory_archive"
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / f"{_REVISION}.py"
)


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_mig_0016_injection_subagent_recall", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Recorder:
    def __init__(self, dialect: str = "postgresql") -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self._bind = type("Bind", (), {"dialect": type("Dialect", (), {"name": dialect})()})()

    def get_bind(self) -> Any:
        return self._bind

    def execute(self, *args: Any) -> None:
        self.calls.append(("execute", args))

    def add_column(self, *args: Any) -> None:
        self.calls.append(("add_column", args))

    def drop_column(self, *args: Any) -> None:
        self.calls.append(("drop_column", args))


def _run(direction: str, dialect: str = "postgresql") -> list[tuple[str, tuple[Any, ...]]]:
    module = _load_migration()
    recorder = _Recorder(dialect)
    module.__dict__["op"] = recorder
    getattr(module, direction)()
    return recorder.calls


def _split(direction: str) -> tuple[tuple[str, Any], list[tuple[str, Any]], tuple[str, Any]]:
    first, *middle, last = _run(direction)
    return first, middle, last


def _assert_sole_head_chain(revision: str, parent: str) -> None:
    script_dir = ScriptDirectory.from_config(make_memory_alembic_config())
    script = script_dir.get_revision(revision)
    assert script is not None
    assert script.down_revision == parent
    assert len(script_dir.get_heads()) == 1
    chain = [item.revision for item in script_dir.walk_revisions()]
    assert chain.index(revision) < chain.index(parent)


def test_revision_chain_has_one_head_and_follows_the_session_archive_revision() -> None:
    _assert_sole_head_chain(_REVISION, _PARENT_REVISION)


def test_revision_id_fits_the_version_column() -> None:
    assert len(_REVISION) <= 32


def test_upgrade_adds_two_nullable_string_columns_with_no_default() -> None:
    _, calls, _ = _split("upgrade")
    assert [name for name, _args in calls] == ["add_column", "add_column"]
    columns = [(table, column) for _name, (table, column) in calls]
    assert [
        (table, column.name, type(column.type), column.type.length, column.nullable)
        for table, column in columns
    ] == [
        ("memory_injection_event", "subagentRecallMode", sa.String, 16, True),
        ("memory_injection_event", "recallOrigin", sa.String, 8, True),
    ]
    assert all(column.server_default is None for _table, column in columns)


def test_downgrade_drops_only_those_two_columns() -> None:
    _, calls, _ = _split("downgrade")
    assert calls == [
        ("drop_column", ("memory_injection_event", "recallOrigin")),
        ("drop_column", ("memory_injection_event", "subagentRecallMode")),
    ]


@pytest.mark.parametrize("direction", ["upgrade", "downgrade"])
def test_the_ddl_runs_between_a_local_lock_timeout_and_its_reset(direction: str) -> None:
    before, calls, after = _split(direction)
    assert before == ("execute", ("SET LOCAL lock_timeout = '3s'",))
    assert len(calls) == 2
    assert after == ("execute", ("RESET lock_timeout",))


def test_the_revision_never_leaves_the_transaction() -> None:
    source = _MIGRATION.read_text()
    assert "autocommit_block" not in source
    assert ".commit()" not in source


def test_upgrade_refuses_a_database_other_than_postgresql() -> None:
    with pytest.raises(RuntimeError, match="PostgreSQL-only"):
        _run("upgrade", dialect="sqlite")


@pytest.mark.parametrize(("name", "length"), [("subagentRecallMode", 16), ("recallOrigin", 8)])
def test_the_columns_match_the_model(name: str, length: int) -> None:
    column = MemoryInjectionEvent.__table__.c[name]
    assert isinstance(column.type, sa.String) and column.type.length == length
    assert column.nullable is True
    assert column.default is None and column.server_default is None
