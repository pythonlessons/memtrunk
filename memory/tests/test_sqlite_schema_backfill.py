"""An existing SQLite file gains the columns and tables a newer model adds: ``create_all`` alone
never alters a table that already exists."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect, select
from sqlalchemy.orm import Session

from memtrunk_memory.shared.models import MemoryBase, MemoryPrincipal
from memtrunk_memory.shared.platform.migrations import run_memory_migrations_upgrade_head
from tests.settings_support import reset_settings_caches

_COLUMN = "summarizerFallbackAllowed"


@pytest.fixture
def sqlite_file(tmp_path, monkeypatch) -> Path:
    file = tmp_path / "memory.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    reset_settings_caches()
    return file


def _downgrade_to_pre_fallback_schema(file: Path) -> None:
    with closing(sqlite3.connect(file)) as conn, conn:
        conn.execute("DROP TABLE memory_fallback_summarizer")
        conn.execute(f"ALTER TABLE memory_principal DROP COLUMN {_COLUMN}")
        conn.execute(
            "INSERT INTO memory_principal (userId, role, enabled, links, syncedAt) VALUES (?, ?, ?, ?, ?)",
            ("existing-user", "member", 1, "{}", "2026-10-01T00:00:00.000Z"),
        )


def _columns(file: Path, table: str) -> set[str]:
    engine = create_engine(f"sqlite:///{file}")
    try:
        inspector = inspect(engine)
        return (
            {c["name"] for c in inspector.get_columns(table)}
            if inspector.has_table(table)
            else set()
        )
    finally:
        engine.dispose()


def _principals(file: Path) -> list[MemoryPrincipal]:
    engine = create_engine(f"sqlite:///{file}")
    try:
        with Session(engine) as session:
            return list(session.scalars(select(MemoryPrincipal)))
    finally:
        engine.dispose()


def test_an_older_file_gains_the_missing_table_and_column_and_keeps_its_rows(sqlite_file):
    run_memory_migrations_upgrade_head()
    _downgrade_to_pre_fallback_schema(sqlite_file)
    assert _COLUMN not in _columns(sqlite_file, "memory_principal")
    assert not _columns(sqlite_file, "memory_fallback_summarizer")

    run_memory_migrations_upgrade_head()

    assert _COLUMN in _columns(sqlite_file, "memory_principal")
    assert _columns(sqlite_file, "memory_fallback_summarizer")
    (row,) = _principals(sqlite_file)
    assert (row.userId, row.enabled, row.summarizerFallbackAllowed) == (
        "existing-user",
        True,
        False,
    )


def test_running_it_again_changes_nothing(sqlite_file):
    run_memory_migrations_upgrade_head()
    _downgrade_to_pre_fallback_schema(sqlite_file)
    run_memory_migrations_upgrade_head()
    before = {
        table.name: _columns(sqlite_file, table.name) for table in MemoryBase.metadata.sorted_tables
    }

    run_memory_migrations_upgrade_head()

    assert {name: _columns(sqlite_file, name) for name in before} == before
    assert len(_principals(sqlite_file)) == 1


def test_a_current_file_is_left_alone(sqlite_file):
    run_memory_migrations_upgrade_head()
    expected = {
        table.name: {c.name for c in table.columns} for table in MemoryBase.metadata.sorted_tables
    }
    run_memory_migrations_upgrade_head()
    assert {name: _columns(sqlite_file, name) for name in expected} == expected
