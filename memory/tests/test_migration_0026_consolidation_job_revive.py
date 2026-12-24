"""DB-free tests of revision 0026_consolidation_job_revive.

A fake ``op`` records the calls that the revision makes. The live proof (the columns on a real
server and the round trip) is in test_digest_queue_pg.py.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import sqlalchemy as sa
from alembic.script import ScriptDirectory

from memtrunk_memory.shared import data_migration
from memtrunk_memory.shared.models import ConsolidationJob
from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

_REVISION = "0026_consolidation_job_revive"
_PARENT_REVISION = "0025_facts_hnsw_index"
_COLUMNS = ("reviveCount", "deadAt", "reviveNotBefore")
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / f"{_REVISION}.py"
)


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_mig_0026_job_revive", _MIGRATION)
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


def test_the_revision_follows_the_facts_index_and_is_the_only_head() -> None:
    script_dir = ScriptDirectory.from_config(make_memory_alembic_config())
    script = script_dir.get_revision(_REVISION)
    assert script is not None
    assert script.down_revision == _PARENT_REVISION
    assert script_dir.get_heads() == [_REVISION]
    assert len(_REVISION) <= 32


def test_upgrade_adds_the_three_columns_of_the_model_under_a_lock_timeout() -> None:
    calls = _run("upgrade")

    assert [name for name, _args, _kwargs in calls] == [
        "execute",
        "add_column",
        "add_column",
        "add_column",
        "execute",
    ]
    assert calls[0][1] == ("SET LOCAL lock_timeout = '3s'",)
    model = ConsolidationJob.__table__
    for (_name, (table, column), kwargs), expected in zip(calls[1:4], _COLUMNS, strict=True):
        assert (table, column.name, kwargs) == (model.name, expected, {"if_not_exists": True})
        assert column.nullable == model.c[expected].nullable
        assert type(column.type) is type(model.c[expected].type)
        assert str(getattr(column.server_default, "arg", None)) == str(
            getattr(model.c[expected].server_default, "arg", None)
        )


def test_downgrade_drops_the_three_columns() -> None:
    drops = [args for name, args, _kwargs in _run("downgrade") if name == "drop_column"]
    assert sorted(drops) == sorted(("consolidation_job", column) for column in _COLUMNS)


def test_upgrade_refuses_a_database_other_than_postgresql() -> None:
    with pytest.raises(RuntimeError, match="PostgreSQL-only"):
        _run("upgrade", dialect="sqlite")


def test_the_data_copy_does_not_read_the_new_columns() -> None:
    table = ConsolidationJob.__table__
    assert isinstance(table, sa.Table)
    assert not set(_COLUMNS) & set(data_migration._copy_columns(table))
