"""DB-free tests of revision 0011_halfvec_parent_hnsw.

A fake ``op`` records the statements and the autocommit boundaries that the revision emits on
PostgreSQL, online and offline. The live proof (index states, recovery from an INVALID leftover,
the round trip) is in test_migration_revisions_pg.py. The live plan proof for the three builders
is in test_nearest_semantic_facts_pg.py.
"""

from __future__ import annotations

import importlib.util
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest
from alembic.script import ScriptDirectory

from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

_REVISION = "0011_halfvec_parent_hnsw"
_PARENT_REVISION = "0010_judge_project_state"
_NEW_INDEX = "ix_session_memory_embedding_hnsw_half"
_OLD_INDEX = "ix_session_memory_embedding_hnsw"
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / f"{_REVISION}.py"
)
_CREATE_NEW = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {_NEW_INDEX} "
    "ON session_memory USING hnsw ((embedding::halfvec(384)) halfvec_cosine_ops)"
)
_DROP_NEW = f"DROP INDEX CONCURRENTLY IF EXISTS {_NEW_INDEX}"
_CREATE_OLD = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {_OLD_INDEX} "
    "ON session_memory USING hnsw (embedding vector_cosine_ops)"
)
_DROP_OLD = f"DROP INDEX CONCURRENTLY IF EXISTS {_OLD_INDEX}"
_LOCK = "SET lock_timeout = '30s'"
_UNLOCK = "RESET lock_timeout"
_SERIAL = "SET max_parallel_maintenance_workers = 0"
_PARALLEL_RESET = "RESET max_parallel_maintenance_workers"
_VERSION = "read vector version"


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_mig_0011_halfvec_parent_hnsw", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Recorder:
    """Fake ``op`` and bind that record the order of events.

    ``invalid`` names the indexes that the state probe reports INVALID. ``extversion`` is the
    version of the ``vector`` extension, or None when it is not installed."""

    def __init__(
        self,
        *,
        dialect: str = "postgresql",
        invalid: tuple[str, ...] = (),
        extversion: str | None = "0.8.0",
        offline: bool = False,
        fail_on: str | None = None,
    ) -> None:
        self.events: list[str] = []
        self.fail_on = fail_on
        outer = self

        class _Result:
            def __init__(self, value) -> None:  # noqa: ANN001
                self._value = value

            def scalar(self):  # noqa: ANN202
                return self._value

        class _Bind:
            def __init__(self) -> None:
                self.dialect = type("Dialect", (), {"name": dialect})()

            def execute(self, statement, params=None) -> _Result:  # noqa: ANN001
                if params is None:
                    outer.events.append(_VERSION)
                    return _Result(extversion)
                outer.events.append(f"probe {params['name']}")
                return _Result(False if params["name"] in invalid else None)

            def commit(self) -> None:
                outer.events.append("commit")

        class _Context:
            as_sql = offline

            @contextmanager
            def autocommit_block(self):  # noqa: ANN202
                outer.events.append("enter-autocommit")
                try:
                    yield
                finally:
                    outer.events.append("exit-autocommit")

        self._bind, self._context = _Bind(), _Context()

    def get_bind(self):  # noqa: ANN201
        return self._bind

    def get_context(self):  # noqa: ANN201
        return self._context

    def execute(self, sql: str) -> None:
        self.events.append(sql)
        if self.fail_on is not None and sql.startswith(self.fail_on):
            raise RuntimeError("build failed")


def _run(direction: str, **kwargs) -> list[str]:  # noqa: ANN003
    module = _load_migration()
    recorder = _Recorder(**kwargs)
    module.__dict__["op"] = recorder
    getattr(module, direction)()
    return recorder.events


def test_revision_chain_has_one_head_and_follows_the_judge_project_revision() -> None:
    script_dir = ScriptDirectory.from_config(make_memory_alembic_config())
    script = script_dir.get_revision(_REVISION)
    assert script is not None
    assert script.down_revision == _PARENT_REVISION
    assert len(script_dir.get_heads()) == 1
    chain = [revision.revision for revision in script_dir.walk_revisions()]
    assert chain.index(_REVISION) < chain.index(_PARENT_REVISION)


def test_revision_id_fits_the_version_column() -> None:
    assert len(_REVISION) <= 32


def test_expand_contract_ack_names_both_indexes() -> None:
    ack = _load_migration().EXPAND_CONTRACT_ACK
    assert _OLD_INDEX in ack
    assert "downgrade" in ack


def test_upgrade_builds_the_half_index_then_drops_the_plain_index() -> None:
    assert _run("upgrade") == [
        _VERSION,
        f"probe {_NEW_INDEX}",
        "commit",
        "enter-autocommit",
        _LOCK,
        _SERIAL,
        _CREATE_NEW,
        _DROP_OLD,
        _PARALLEL_RESET,
        _UNLOCK,
        "exit-autocommit",
    ]


def test_upgrade_drops_an_invalid_leftover_of_the_half_index_first() -> None:
    assert _run("upgrade", invalid=(_NEW_INDEX,)) == [
        _VERSION,
        f"probe {_NEW_INDEX}",
        "commit",
        "enter-autocommit",
        _LOCK,
        _SERIAL,
        _DROP_NEW,
        _CREATE_NEW,
        _DROP_OLD,
        _PARALLEL_RESET,
        _UNLOCK,
        "exit-autocommit",
    ]


def test_upgrade_never_drops_a_valid_half_index() -> None:
    assert _DROP_NEW not in _run("upgrade")


def test_upgrade_creates_the_new_index_before_it_drops_the_old_one() -> None:
    events = _run("upgrade")
    assert events.index(_CREATE_NEW) < events.index(_DROP_OLD)


def test_downgrade_rebuilds_the_plain_index_then_drops_the_half_index() -> None:
    assert _run("downgrade") == [
        f"probe {_OLD_INDEX}",
        "commit",
        "enter-autocommit",
        _LOCK,
        _SERIAL,
        _CREATE_OLD,
        _DROP_NEW,
        _PARALLEL_RESET,
        _UNLOCK,
        "exit-autocommit",
    ]


def test_downgrade_drops_an_invalid_leftover_of_the_plain_index_first() -> None:
    assert _run("downgrade", invalid=(_OLD_INDEX,)) == [
        f"probe {_OLD_INDEX}",
        "commit",
        "enter-autocommit",
        _LOCK,
        _SERIAL,
        _DROP_OLD,
        _CREATE_OLD,
        _DROP_NEW,
        _PARALLEL_RESET,
        _UNLOCK,
        "exit-autocommit",
    ]


def test_downgrade_creates_the_plain_index_before_it_drops_the_half_index() -> None:
    events = _run("downgrade")
    assert events.index(_CREATE_OLD) < events.index(_DROP_NEW)


@pytest.mark.parametrize(
    ("direction", "build"),
    [
        pytest.param("upgrade", _CREATE_NEW, id="upgrade"),
        pytest.param("downgrade", _CREATE_OLD, id="downgrade"),
    ],
)
def test_the_build_runs_without_parallel_workers(direction: str, build: str) -> None:
    events = _run(direction)
    assert events.index(_SERIAL) < events.index(build) < events.index(_PARALLEL_RESET)
    assert events.count(_SERIAL) == events.count(_PARALLEL_RESET) == 1


@pytest.mark.parametrize(
    ("direction", "build"),
    [
        pytest.param("upgrade", _CREATE_NEW, id="upgrade"),
        pytest.param("downgrade", _CREATE_OLD, id="downgrade"),
    ],
)
def test_the_worker_setting_is_reset_when_the_build_fails(direction: str, build: str) -> None:
    module = _load_migration()
    recorder = _Recorder(fail_on=build)
    module.__dict__["op"] = recorder
    with pytest.raises(RuntimeError, match="build failed"):
        getattr(module, direction)()
    assert recorder.events[-3:] == [_PARALLEL_RESET, _UNLOCK, "exit-autocommit"]


@pytest.mark.parametrize("version", ["0.7.0", "0.7.4", "0.8.0", "0.10.1", "1.0.0"])
def test_upgrade_accepts_a_pgvector_that_has_halfvec(version: str) -> None:
    assert _CREATE_NEW in _run("upgrade", extversion=version)


@pytest.mark.parametrize("version", ["0.6.2", "0.5.1", "0.1.0"])
def test_upgrade_refuses_a_pgvector_below_0_7_0_before_it_changes_anything(version: str) -> None:
    module = _load_migration()
    recorder = _Recorder(extversion=version)
    module.__dict__["op"] = recorder
    with pytest.raises(RuntimeError, match=rf"pgvector {version}.*0\.7\.0"):
        module.upgrade()
    assert recorder.events == [_VERSION]


def test_upgrade_refuses_a_missing_vector_extension() -> None:
    module = _load_migration()
    recorder = _Recorder(extversion=None)
    module.__dict__["op"] = recorder
    with pytest.raises(RuntimeError, match="not installed"):
        module.upgrade()
    assert recorder.events == [_VERSION]


@pytest.mark.parametrize("direction", ["upgrade", "downgrade"])
def test_the_revision_refuses_another_dialect_like_its_siblings(direction: str) -> None:
    module = _load_migration()
    recorder = _Recorder(dialect="sqlite")
    module.__dict__["op"] = recorder
    with pytest.raises(RuntimeError, match="PostgreSQL-only"):
        getattr(module, direction)()
    assert recorder.events == []


def test_offline_upgrade_renders_the_transaction_boundaries_without_probing() -> None:
    assert _run("upgrade", offline=True) == [
        "COMMIT",
        _LOCK,
        _SERIAL,
        _CREATE_NEW,
        _DROP_OLD,
        _PARALLEL_RESET,
        _UNLOCK,
        "BEGIN",
    ]


def test_offline_downgrade_renders_the_transaction_boundaries_without_probing() -> None:
    assert _run("downgrade", offline=True) == [
        "COMMIT",
        _LOCK,
        _SERIAL,
        _CREATE_OLD,
        _DROP_NEW,
        _PARALLEL_RESET,
        _UNLOCK,
        "BEGIN",
    ]
