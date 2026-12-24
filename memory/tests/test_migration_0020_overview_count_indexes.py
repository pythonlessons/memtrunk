"""Tests of revision 0020_overview_count_indexes and of the reads that its indexes serve.

A fake ``op`` records the statements and the autocommit boundaries that the revision emits on
PostgreSQL, online and offline. The live proof (index state, plans, round trip) is in
test_migration_revisions_pg.py. The guard tests pin the predicate of each partial index to the
statement of its read. The behaviour tests use SQLite.
"""

from __future__ import annotations

import importlib.util
import re
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest
from alembic.script import ScriptDirectory
from sqlalchemy import event
from sqlalchemy.dialects import postgresql

from memtrunk_memory.repositories import stats
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

_REVISION = "0020_overview_count_indexes"
_PARENT_REVISION = "0019_session_memory_agent_id"
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / f"{_REVISION}.py"
)
_KNOWLEDGE_TYPE = "ix_session_memory_userId_knowledgeType"
_DOC_PATH = "ix_session_memory_userId_docPath_knowledge"
_ENTITY = "ix_memory_entity_userId"
_MENTION = "ix_memory_entity_mention_userId"
_NAMES = [_KNOWLEDGE_TYPE, _DOC_PATH, _ENTITY, _MENTION]
_CREATES = [
    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS "{_KNOWLEDGE_TYPE}" ON session_memory ("userId", "knowledgeType") WHERE "knowledgeType" IS NOT NULL',
    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS "{_DOC_PATH}" ON session_memory ("userId", "docPath") WHERE tier = \'knowledge\'',
    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS "{_ENTITY}" ON memory_entity ("userId")',
    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS "{_MENTION}" ON memory_entity_mention ("userId")',
]
_DROPS = [f'DROP INDEX CONCURRENTLY IF EXISTS "{name}"' for name in _NAMES]
_SETTINGS = ["SET lock_timeout = '30s'", "SET max_parallel_maintenance_workers = 0"]
_RESETS = ["RESET max_parallel_maintenance_workers", "RESET lock_timeout"]


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_mig_0020_overview_count_indexes", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Recorder:
    """Fake ``op`` and bind that record the order of events.

    ``invalid`` names the indexes that the state probe reports INVALID."""

    def __init__(
        self,
        *,
        dialect: str = "postgresql",
        invalid: tuple[str, ...] = (),
        offline: bool = False,
    ) -> None:
        self.events: list[str] = []
        outer = self

        class _Result:
            def __init__(self, value) -> None:  # noqa: ANN001
                self._value = value

            def scalar(self):  # noqa: ANN202
                return self._value

        class _Bind:
            def __init__(self) -> None:
                self.dialect = type("Dialect", (), {"name": dialect})()

            def execute(self, statement, params) -> _Result:  # noqa: ANN001
                outer.events.append(f"probe {params['name']}")
                return _Result(False if params["name"].strip('"') in invalid else None)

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


def _assert_sole_head_chain(revision: str, parent: str) -> None:
    script_dir = ScriptDirectory.from_config(make_memory_alembic_config())
    script = script_dir.get_revision(revision)
    assert script is not None
    assert script.down_revision == parent
    assert len(script_dir.get_heads()) == 1
    chain = [item.revision for item in script_dir.walk_revisions()]
    assert chain.index(revision) < chain.index(parent)


def test_revision_chain_has_one_head_and_follows_the_session_agent_id_revision() -> None:
    _assert_sole_head_chain(_REVISION, _PARENT_REVISION)


def test_revision_id_fits_the_version_column() -> None:
    assert len(_REVISION) <= 32


def test_the_module_constants_are_the_source_of_the_four_indexes() -> None:
    assert [name for name, *_ in _load_migration().INDEXES] == _NAMES


def test_expand_contract_ack_limits_the_drop_to_a_leftover_and_the_downgrade() -> None:
    ack = _load_migration().EXPAND_CONTRACT_ACK
    assert "INVALID leftover" in ack
    assert "downgrade" in ack


def test_upgrade_builds_the_four_indexes_concurrently_inside_one_autocommit_block() -> None:
    assert _run("upgrade") == [
        *[f'probe "{name}"' for name in _NAMES],
        "commit",
        "enter-autocommit",
        *_SETTINGS,
        *_CREATES,
        *_RESETS,
        "exit-autocommit",
    ]


def test_the_indexes_are_plain_btrees_with_no_hnsw_and_no_included_columns() -> None:
    sql = " ".join(_run("upgrade") + _run("downgrade"))
    assert "hnsw" not in sql.lower()
    assert "INCLUDE" not in sql and "USING" not in sql


def test_upgrade_drops_only_an_invalid_leftover_before_it_builds() -> None:
    events = _run("upgrade", invalid=(_MENTION, _KNOWLEDGE_TYPE))
    drops = [event for event in events if "DROP" in event]
    assert drops == [_DROPS[0], _DROPS[3]]
    first_create = events.index(_CREATES[0])
    assert max(events.index(drop) for drop in drops) < first_create


def test_upgrade_keeps_valid_existing_indexes() -> None:
    assert not any("DROP" in event for event in _run("upgrade"))


def test_downgrade_drops_only_the_four_indexes_inside_one_autocommit_block() -> None:
    assert _run("downgrade") == [
        "commit",
        "enter-autocommit",
        *_SETTINGS,
        *_DROPS,
        *_RESETS,
        "exit-autocommit",
    ]


def test_the_settings_reset_when_a_build_fails() -> None:
    module = _load_migration()
    recorder = _Recorder()
    module.__dict__["op"] = recorder

    def failing(sql: str) -> None:
        recorder.events.append(sql)
        if sql == _CREATES[1]:
            raise RuntimeError("build failed")

    recorder.execute = failing  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="build failed"):
        module.upgrade()
    assert recorder.events[-2:] == _RESETS
    assert _CREATES[2] not in recorder.events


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
        *_SETTINGS,
        *_CREATES,
        *_RESETS,
        "BEGIN",
    ]


def test_offline_downgrade_renders_the_transaction_boundaries_without_probing() -> None:
    assert _run("downgrade", offline=True) == [
        "COMMIT",
        *_SETTINGS,
        *_DROPS,
        *_RESETS,
        "BEGIN",
    ]


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text.replace("session_memory.", "")).upper()


async def _statement_of(read, db_engine, *, statements: int = 1) -> tuple[str, dict]:  # noqa: ANN001
    """The PostgreSQL text and the bound parameters of the first statement that a read runs.

    A count runs a second statement for the hidden rows of the subagent turn-facts stage and a
    third one for the restatements. The first statement is the one that the partial index of this
    revision serves.
    """
    seen: list = []
    engine = db_engine.sync_engine

    def _on(_conn, clauseelement, _multiparams, _params, _execution_options) -> None:  # noqa: ANN001
        seen.append(clauseelement)

    event.listen(engine, "before_execute", _on)
    try:
        await read(get_memory_sessionmaker(), user_id="u1")
    finally:
        event.remove(engine, "before_execute", _on)
    assert len(seen) == statements
    compiled = seen[0].compile(dialect=postgresql.dialect())
    return _squash(str(compiled)), compiled.params


async def test_the_knowledge_type_count_keeps_the_predicate_of_its_partial_index(db_engine) -> None:
    predicate = dict((name, pred) for name, _, _, pred in _load_migration().INDEXES)[
        _KNOWLEDGE_TYPE
    ]

    sql, _ = await _statement_of(stats.knowledge_type_counts, db_engine, statements=3)

    assert _squash(predicate) in sql


async def test_the_knowledge_doc_count_renders_the_tier_as_a_literal_not_a_parameter(
    db_engine,
) -> None:
    """A bound tier hides the predicate of the partial index from the planner under a generic
    plan, and the planner then falls back to the plain tier index."""
    predicate = dict((name, pred) for name, _, _, pred in _load_migration().INDEXES)[_DOC_PATH]

    sql, params = await _statement_of(stats.count_knowledge_docs, db_engine)

    assert _squash(predicate) in sql
    assert "knowledge" not in params.values()
