"""Tests of revision c9e4a7b2d158 (the md5 index of the latest semantic text) and of the read it serves.

A fake ``op`` records the statements and the autocommit boundaries that the revision emits on
PostgreSQL, online and offline. The live proof (index state, plans, round trip) is in
test_migration_c9e4a7b2d158_latest_semantic_text_md5_index_pg.py. The guard tests pin the
expression and the predicate of the partial index to the statement of its read. The planner uses
an index only when both match the query clause exactly, so a change of the query or of the index
alone must fail a test here.
"""

from __future__ import annotations

import importlib.util
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from alembic.script import ScriptDirectory
from sqlalchemy.dialects import postgresql

from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

_REVISION = "c9e4a7b2d158"
_PARENT_REVISION = "0021_drop_mention_entityid_index"
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / "c9e4a7b2d158_latest_semantic_text_md5_index.py"
)
_INDEX = "ix_session_memory_latest_semantic_text_md5"
_WHITESPACE_LITERAL = (
    "E'\\u0009\\u000a\\u000b\\u000c\\u000d\\u001c\\u001d\\u001e\\u001f\\u0020\\u0085\\u00a0\\u1680"
    "\\u2000\\u2001\\u2002\\u2003\\u2004\\u2005\\u2006\\u2007\\u2008\\u2009\\u200a"
    "\\u2028\\u2029\\u202f\\u205f\\u3000'"
)
_CREATE = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {_INDEX} ON session_memory "
    f'("userId", md5(lower(btrim(content, {_WHITESPACE_LITERAL})))) '
    "WHERE tier = 'semantic' AND \"isLatest\" IS TRUE"
)
_DROP = f"DROP INDEX CONCURRENTLY IF EXISTS {_INDEX}"
_PROBE = f"probe {_INDEX}"
_SETTINGS = ["SET lock_timeout = '30s'", "SET max_parallel_maintenance_workers = 0"]
_RESETS = ["RESET max_parallel_maintenance_workers", "RESET lock_timeout"]


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_mig_c9e4a7b2d158", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Recorder:
    """Fake ``op`` and bind that record the order of events.

    ``invalid`` makes the state probe report the index INVALID."""

    def __init__(
        self, *, dialect: str = "postgresql", invalid: bool = False, offline: bool = False
    ) -> None:
        self.events: list[str] = []
        outer = self

        class _Result:
            def __init__(self, value: bool | None) -> None:
                self._value = value

            def scalar(self) -> bool | None:
                return self._value

        class _Bind:
            def __init__(self) -> None:
                self.dialect = type("Dialect", (), {"name": dialect})()

            def execute(self, statement: Any, params: dict[str, str]) -> _Result:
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

    def get_bind(self):  # noqa: ANN201
        return self._bind

    def get_context(self):  # noqa: ANN201
        return self._context

    def execute(self, sql: str) -> None:
        self.events.append(sql)


def _run(direction: str, **kwargs: Any) -> list[str]:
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


def test_revision_chain_has_one_head_and_follows_the_mention_index_revision() -> None:
    _assert_sole_head_chain(_REVISION, _PARENT_REVISION)


def test_revision_id_fits_the_version_column() -> None:
    assert len(_REVISION) <= 32


def test_expand_contract_ack_limits_the_drop_to_a_leftover_and_the_downgrade() -> None:
    ack = _load_migration().EXPAND_CONTRACT_ACK
    assert "INVALID leftover" in ack
    assert "downgrade" in ack


def test_the_index_ddl_is_pinned_text() -> None:
    assert _load_migration().CREATE_TEXT_INDEX == _CREATE


def test_upgrade_builds_the_index_concurrently_inside_one_autocommit_block() -> None:
    assert _run("upgrade") == [
        _PROBE,
        "commit",
        "enter-autocommit",
        *_SETTINGS,
        _CREATE,
        *_RESETS,
        "exit-autocommit",
    ]


def test_upgrade_drops_an_invalid_leftover_before_it_builds() -> None:
    events = _run("upgrade", invalid=True)
    assert [event for event in events if "DROP" in event] == [_DROP]
    assert events.index(_DROP) < events.index(_CREATE)


def test_upgrade_keeps_a_valid_existing_index() -> None:
    assert not any("DROP" in event for event in _run("upgrade"))


def test_the_index_is_a_plain_btree_with_no_hnsw_and_no_included_columns() -> None:
    sql = " ".join(_run("upgrade") + _run("downgrade"))
    assert "hnsw" not in sql.lower()
    assert "INCLUDE" not in sql and "USING" not in sql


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
    recorder = _Recorder()
    module.__dict__["op"] = recorder

    def failing(sql: str) -> None:
        recorder.events.append(sql)
        if sql == _CREATE:
            raise RuntimeError("build failed")

    recorder.execute = failing  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="build failed"):
        module.upgrade()
    assert recorder.events[-2:] == _RESETS


@pytest.mark.parametrize("direction", ["upgrade", "downgrade"])
def test_the_revision_refuses_another_dialect_like_its_siblings(direction: str) -> None:
    module = _load_migration()
    recorder = _Recorder(dialect="sqlite")
    module.__dict__["op"] = recorder
    with pytest.raises(RuntimeError, match="PostgreSQL-only"):
        getattr(module, direction)()
    assert recorder.events == []


def test_offline_upgrade_renders_the_transaction_boundaries_without_probing() -> None:
    assert _run("upgrade", offline=True) == ["COMMIT", *_SETTINGS, _CREATE, *_RESETS, "BEGIN"]


def test_offline_downgrade_renders_the_transaction_boundaries_without_probing() -> None:
    assert _run("downgrade", offline=True) == ["COMMIT", *_SETTINGS, _DROP, *_RESETS, "BEGIN"]


class _Rows:
    def all(self) -> list[Any]:
        return []


class _CapturingSession:
    """A PostgreSQL-dialect session stub that keeps the SELECT statements the repository builds."""

    bind = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

    def __init__(self) -> None:
        self.statements: list[sa.Select[Any]] = []

    async def execute(self, stmt: Any) -> _Rows:
        if isinstance(stmt, sa.Select):
            self.statements.append(stmt)
        return _Rows()


def _render(stmt: sa.Select[Any]) -> str:
    compiled = stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})
    return str(compiled).replace("session_memory.", "")


def test_the_migration_whitespace_equals_the_runtime_whitespace() -> None:
    assert _load_migration().WHITESPACE == repo._python_whitespace()


def test_the_text_index_expression_is_the_one_the_query_compares() -> None:
    migration = _load_migration()
    quoted = "'" + repo._python_whitespace() + "'"
    expected = migration.DIGEST_EXPRESSION.format(column="content", whitespace=quoted)

    assert expected in _render(sa.select(repo._latest_semantic_text_digest()))
    assert (
        migration.DIGEST_EXPRESSION.format(column="content", whitespace=_WHITESPACE_LITERAL)
        in migration.CREATE_TEXT_INDEX
    )


async def test_the_read_filters_on_the_index_expression_and_predicate() -> None:
    migration = _load_migration()
    session = _CapturingSession()

    await repo.get_semantic_facts(None, user_id="u-1", texts=["a fact"], session=session)  # type: ignore[arg-type]

    (stmt,) = session.statements
    rendered = _render(stmt)
    quoted = "'" + repo._python_whitespace() + "'"
    row_side = migration.DIGEST_EXPRESSION.format(column="content", whitespace=quoted)
    claim_side = migration.DIGEST_EXPRESSION.format(column="claim", whitespace=quoted)
    assert f"{row_side} = ANY (CAST((SELECT array_agg({claim_side})" in rendered
    assert "FROM unnest(ARRAY['a fact']) AS claim" in rendered
    assert "tier = 'semantic'" in rendered
    assert '"isLatest" IS true' in rendered
    assert "\"userId\" = 'u-1'" in rendered
    assert "WHERE tier = 'semantic' AND \"isLatest\" IS TRUE" in migration.CREATE_TEXT_INDEX
