"""DB-free tests of revision 0025_facts_hnsw_index.

A fake ``op`` records the statements and the autocommit boundaries that the revision emits, online
and offline. The live proof (round trip, invalid leftover, writes during the build, plans) is in
test_nearest_semantic_facts_pg.py.
"""

from __future__ import annotations

import importlib.util
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from alembic.script import ScriptDirectory

from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

_REVISION = "0025_facts_hnsw_index"
_PARENT_REVISION = "0024_recall_total"
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / f"{_REVISION}.py"
)
_NAME = "ix_session_memory_facts_hnsw_half"
_CREATE = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {_NAME} ON session_memory "
    "USING hnsw ((embedding::halfvec(384)) halfvec_cosine_ops) "
    "WHERE \"isLatest\" IS TRUE AND tier IN ('semantic', 'procedural')"
)
_DROP = f"DROP INDEX CONCURRENTLY IF EXISTS {_NAME}"
_SETTINGS = ["SET lock_timeout = '30s'", "SET max_parallel_maintenance_workers = 0"]
_RESETS = ["RESET max_parallel_maintenance_workers", "RESET lock_timeout"]


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_mig_0025_facts_hnsw_index", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Recorder:
    """Fake ``op`` and bind that record the order of events."""

    def __init__(
        self,
        *,
        dialect: str = "postgresql",
        invalid: bool = False,
        offline: bool = False,
        version: str | None = "0.8.0",
        fail_on: str | None = None,
    ) -> None:
        self.events: list[str] = []
        self._fail_on = fail_on
        outer = self

        class _Result:
            def __init__(self, value: Any) -> None:
                self._value = value

            def scalar(self) -> Any:
                return self._value

        class _Bind:
            def __init__(self) -> None:
                self.dialect = type("Dialect", (), {"name": dialect})()

            def execute(self, statement: Any, params: Any = None) -> _Result:
                if params is None:
                    outer.events.append("probe version")
                    return _Result(version)
                outer.events.append(f"probe {params['name']}")
                return _Result(False if invalid else None)

            def commit(self) -> None:
                outer.events.append("commit")

        class _Context:
            as_sql = offline

            @contextmanager
            def autocommit_block(self):  # noqa: ANN202
                outer.events.append("enter-autocommit")
                yield
                outer.events.append("exit-autocommit")

        self._bind, self._context = _Bind(), _Context()

    def get_bind(self) -> Any:
        return self._bind

    def get_context(self) -> Any:
        return self._context

    def execute(self, sql: str) -> None:
        self.events.append(sql)
        if sql == self._fail_on:
            raise RuntimeError("build failed")


def _run(direction: str, **kwargs: Any) -> list[str]:
    module = _load_migration()
    recorder = _Recorder(**kwargs)
    module.__dict__["op"] = recorder
    getattr(module, direction)()
    return recorder.events


def test_the_revision_follows_the_recall_total_revision_and_there_is_one_head() -> None:
    script_dir = ScriptDirectory.from_config(make_memory_alembic_config())
    script = script_dir.get_revision(_REVISION)
    assert script is not None
    assert script.down_revision == _PARENT_REVISION
    assert len(script_dir.get_heads()) == 1
    assert len(_REVISION) <= 32


def test_upgrade_builds_the_partial_index_concurrently_inside_one_autocommit_block() -> None:
    assert _run("upgrade") == [
        "probe version",
        f"probe {_NAME}",
        "commit",
        "enter-autocommit",
        *_SETTINGS,
        _CREATE,
        *_RESETS,
        "exit-autocommit",
    ]


def test_upgrade_drops_only_an_invalid_leftover_before_it_builds() -> None:
    events = _run("upgrade", invalid=True)
    assert [event for event in events if "DROP" in event] == [_DROP]
    assert events.index(_DROP) < events.index(_CREATE)


def test_offline_upgrade_renders_no_probe_and_no_drop() -> None:
    assert _run("upgrade", offline=True) == [
        "COMMIT",
        *_SETTINGS,
        _CREATE,
        *_RESETS,
        "BEGIN",
    ]


@pytest.mark.parametrize(
    ("version", "message"), [("0.6.2", "needs pgvector 0.7.0"), (None, "not installed")]
)
def test_upgrade_stops_without_halfvec(version: str | None, message: str) -> None:
    with pytest.raises(RuntimeError, match=message):
        _run("upgrade", version=version)


def test_downgrade_drops_only_the_index_inside_one_autocommit_block() -> None:
    assert _run("downgrade") == [
        "commit",
        "enter-autocommit",
        *_SETTINGS,
        _DROP,
        *_RESETS,
        "exit-autocommit",
    ]


def test_the_settings_reset_when_the_build_fails() -> None:
    module = _load_migration()
    recorder = _Recorder(fail_on=_CREATE)
    module.__dict__["op"] = recorder

    with pytest.raises(RuntimeError, match="build failed"):
        module.upgrade()

    assert recorder.events[-2:] == _RESETS


def test_expand_contract_ack_limits_the_drop_to_a_leftover_and_the_downgrade() -> None:
    ack = _load_migration().EXPAND_CONTRACT_ACK
    assert "INVALID leftover" in ack
    assert "downgrade" in ack


@pytest.mark.parametrize("direction", ["upgrade", "downgrade"])
def test_the_revision_refuses_a_database_other_than_postgresql(direction: str) -> None:
    with pytest.raises(RuntimeError, match="PostgreSQL-only"):
        _run(direction, dialect="sqlite")
