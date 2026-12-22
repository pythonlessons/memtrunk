"""DB-free tests of revision 0021_drop_mention_entityid_index and of the model it matches.

A fake ``op`` records the statements and the autocommit boundaries that the revision emits on
PostgreSQL, online and offline. The live proof (index state, round trip, guard) is in
test_migration_revisions_pg.py.
"""

from __future__ import annotations

import importlib.util
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from alembic.script import ScriptDirectory

from memtrunk_memory.shared.models import MemoryEntityMention
from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

_REVISION = "0021_drop_mention_entityid_index"
_PARENT_REVISION = "0020_overview_count_indexes"
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / f"{_REVISION}.py"
)
_PLAIN = "ix_memory_entity_mention_entityId"
_PAIR = "uq_memory_entity_mention_pair"
_PROBE_PAIR = f'probe "{_PAIR}"'
_PROBE_PLAIN = f'probe "{_PLAIN}"'
_DROP = f'DROP INDEX CONCURRENTLY IF EXISTS "{_PLAIN}"'
_CREATE = (
    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS "{_PLAIN}" ON memory_entity_mention ("entityId")'
)
_LOCK = "SET lock_timeout = '30s'"
_RESET_LOCK = "RESET lock_timeout"
_SERIAL = "SET max_parallel_maintenance_workers = 0"
_RESET_SERIAL = "RESET max_parallel_maintenance_workers"
_READY = (True, True)


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_mig_0021_drop_mention_entityid_index", _MIGRATION
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Recorder:
    """Fake ``op`` and bind that record the order of events.

    ``states`` maps an index name to the ``(indisvalid, indisready)`` pair that the state probe
    reports. A name that is not in the map does not exist."""

    def __init__(
        self,
        *,
        dialect: str = "postgresql",
        states: dict[str, tuple[bool, bool]] | None = None,
        offline: bool = False,
    ) -> None:
        self.events: list[str] = []
        outer = self
        known = {_PAIR: _READY} if states is None else states

        class _Result:
            def __init__(self, row) -> None:  # noqa: ANN001
                self._row = row

            def one_or_none(self):  # noqa: ANN202
                return self._row

        class _Bind:
            def __init__(self) -> None:
                self.dialect = type("Dialect", (), {"name": dialect})()

            def execute(self, statement, params) -> _Result:  # noqa: ANN001
                outer.events.append(f"probe {params['name']}")
                state = known.get(params["name"].strip('"'))
                return _Result(state and SimpleNamespace(indisvalid=state[0], indisready=state[1]))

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

    def get_bind(self):  # noqa: ANN201
        return self._bind

    def get_context(self):  # noqa: ANN201
        return self._context

    def execute(self, sql: str) -> None:
        self.events.append(sql)


def _run(direction: str, **kwargs) -> list[str]:  # noqa: ANN003
    module = _load_migration()
    recorder = _Recorder(**kwargs)
    module.__dict__["op"] = recorder
    getattr(module, direction)()
    return recorder.events


def test_revision_chain_has_one_head_and_follows_the_overview_count_revision() -> None:
    script_dir = ScriptDirectory.from_config(make_memory_alembic_config())
    script = script_dir.get_revision(_REVISION)
    assert script is not None
    assert script.down_revision == _PARENT_REVISION
    assert len(script_dir.get_heads()) == 1
    chain = [item.revision for item in script_dir.walk_revisions()]
    assert chain.index(_REVISION) < chain.index(_PARENT_REVISION)


def test_revision_id_fits_the_version_column() -> None:
    assert len(_REVISION) <= 32


def test_the_module_constants_name_the_dropped_and_the_covering_index() -> None:
    module = _load_migration()
    assert (module.PLAIN_INDEX, module.PAIR_INDEX) == (_PLAIN, _PAIR)


def test_expand_contract_ack_names_the_covering_index_and_the_downgrade() -> None:
    ack = _load_migration().EXPAND_CONTRACT_ACK
    assert _PAIR in ack
    assert "downgrade" in ack


def test_upgrade_checks_the_pair_index_then_drops_the_plain_index_outside_a_transaction() -> None:
    assert _run("upgrade") == [
        _PROBE_PAIR,
        "commit",
        "enter-autocommit",
        _LOCK,
        _DROP,
        _RESET_LOCK,
        "exit-autocommit",
    ]


def test_upgrade_sets_no_parallel_worker_limit_and_builds_nothing() -> None:
    sql = " ".join(_run("upgrade"))
    assert "max_parallel_maintenance_workers" not in sql
    assert "CREATE" not in sql


@pytest.mark.parametrize(
    "state", [None, (False, True), (True, False), (False, False)], ids=lambda s: str(s)
)
def test_upgrade_raises_and_drops_nothing_when_the_pair_index_is_not_valid_and_ready(
    state: tuple[bool, bool] | None,
) -> None:
    module = _load_migration()
    recorder = _Recorder(states={} if state is None else {_PAIR: state})
    module.__dict__["op"] = recorder
    with pytest.raises(RuntimeError, match=_PAIR):
        module.upgrade()
    assert recorder.events == [_PROBE_PAIR]


def test_downgrade_builds_the_plain_index_serially_inside_one_autocommit_block() -> None:
    assert _run("downgrade") == [
        _PROBE_PLAIN,
        "commit",
        "enter-autocommit",
        _LOCK,
        _SERIAL,
        _CREATE,
        _RESET_SERIAL,
        _RESET_LOCK,
        "exit-autocommit",
    ]


def test_downgrade_keeps_a_valid_existing_plain_index() -> None:
    events = _run("downgrade", states={_PLAIN: _READY})
    assert _DROP not in events
    assert _CREATE in events


@pytest.mark.parametrize("state", [(False, True), (False, False)])
def test_downgrade_drops_an_invalid_leftover_before_it_builds(state: tuple[bool, bool]) -> None:
    events = _run("downgrade", states={_PLAIN: state})
    assert events.index(_DROP) < events.index(_CREATE)
    assert events.count(_DROP) == 1


def test_the_settings_reset_when_the_drop_fails() -> None:
    module = _load_migration()
    recorder = _Recorder()
    module.__dict__["op"] = recorder

    def failing(sql: str) -> None:
        recorder.events.append(sql)
        if sql == _DROP:
            raise RuntimeError("drop failed")

    recorder.execute = failing  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="drop failed"):
        module.upgrade()
    assert recorder.events[-1] == _RESET_LOCK


def test_the_settings_reset_when_the_build_fails() -> None:
    module = _load_migration()
    recorder = _Recorder()
    module.__dict__["op"] = recorder

    def failing(sql: str) -> None:
        recorder.events.append(sql)
        if sql == _CREATE:
            raise RuntimeError("build failed")

    recorder.execute = failing  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="build failed"):
        module.downgrade()
    assert recorder.events[-2:] == [_RESET_SERIAL, _RESET_LOCK]


@pytest.mark.parametrize("direction", ["upgrade", "downgrade"])
def test_the_revision_refuses_another_dialect_like_its_siblings(direction: str) -> None:
    module = _load_migration()
    recorder = _Recorder(dialect="sqlite")
    module.__dict__["op"] = recorder
    with pytest.raises(RuntimeError, match="PostgreSQL-only"):
        getattr(module, direction)()
    assert recorder.events == []


def test_offline_upgrade_renders_the_transaction_boundaries_without_probing() -> None:
    assert _run("upgrade", offline=True) == ["COMMIT", _LOCK, _DROP, _RESET_LOCK, "BEGIN"]


def test_offline_downgrade_renders_the_transaction_boundaries_without_probing() -> None:
    assert _run("downgrade", offline=True) == [
        "COMMIT",
        _LOCK,
        _SERIAL,
        _CREATE,
        _RESET_SERIAL,
        _RESET_LOCK,
        "BEGIN",
    ]


def test_the_model_no_longer_declares_the_dropped_index_and_keeps_the_covering_one() -> None:
    declared = {index.name: index for index in MemoryEntityMention.__table__.indexes}
    assert _PLAIN not in declared
    assert declared[_PAIR].unique
    assert [column.name for column in declared[_PAIR].columns] == ["entityId", "memoryId"]
