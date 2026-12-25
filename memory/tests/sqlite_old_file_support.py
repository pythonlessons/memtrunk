"""A SQLite file as an older release made it, whose ``session_memory`` has no AUTOINCREMENT."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Boolean, Float, Integer, JSON, LargeBinary, Table, create_engine

from memtrunk_memory.shared.models import MemoryBase, SessionMemory
from memtrunk_memory.shared.platform import sqlite_ids
from memtrunk_memory.shared.vector_codec import pack_vector
from tests.settings_support import reset_settings_caches

TS = "2026-01-01T00:00:00.000Z"
# Columns with a CHECK that the generic values below do not pass.
_CHECKED = {"sourcePath": "retro-sweep", "applied": "stored", "state": "pending"}
_CHECKED |= {"snapshotSource": "agent_idle", "audience": "user"}


def keep_reusing_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give a new file the table of a large file of an older release, which a start leaves as it
    is. SQLite then gives a deleted id to a new row."""
    monkeypatch.setitem(SessionMemory.__table__.dialect_options["sqlite"], "autoincrement", False)
    monkeypatch.setattr(sqlite_ids, "_START_MAX_BYTES", 0)


def make_old_file(file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Create *file* with the schema of an older release and point the settings at it."""
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
    reset_settings_caches()
    engine = create_engine(f"sqlite:///{file}")
    with monkeypatch.context() as old:
        old.setitem(SessionMemory.__table__.dialect_options["sqlite"], "autoincrement", False)
        MemoryBase.metadata.create_all(engine)
    engine.dispose()
    # An install runs its file in WAL mode.
    run_sql(file, "PRAGMA journal_mode=WAL")
    assert "AUTOINCREMENT" not in table_sql(file)


def run_sql(file: Path, statement: str, values: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    with closing(sqlite3.connect(file)) as conn, conn:
        return conn.execute(statement, values).fetchall()


def table_sql(file: Path) -> str:
    statement = "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'session_memory'"
    return run_sql(file, statement)[0][0]


def _value(column: Any) -> Any:
    if column.name in _CHECKED:
        return _CHECKED[column.name]
    match column.type:
        case JSON():
            return "[]"
        case Boolean() | Integer():
            return 1
        case Float():
            return 0.0
        case LargeBinary():
            return b"x"
    return "x"


def insert_row(file: Path, table: Table, **values: Any) -> int:
    """Insert one row with *values*. Each other required column gets a fixed value."""
    required = {
        c.name: _value(c)
        for c in table.columns
        if not c.nullable and c.server_default is None and c is not table.autoincrement_column
    }
    row = {**required, **values}
    names = ", ".join(f'"{name}"' for name in row)
    marks = ", ".join("?" * len(row))
    with closing(sqlite3.connect(file)) as conn, conn:
        cursor = conn.execute(
            f"INSERT INTO {table.name} ({names}) VALUES ({marks})", tuple(row.values())
        )
        return cursor.lastrowid or 0


def add_memory(file: Path, content: str = "a fact", **values: Any) -> int:
    values = {"userId": "a", "ts": TS, "role": "user", "enrichedAt": TS, **values}
    return insert_row(file, SessionMemory.__table__, content=content, **values)


def fill_old_file(file: Path) -> None:
    """Memories with each form of vector, their chunks and a relation."""
    vector = [0.25] * 384
    first = add_memory(file, "the deploy key is in the cabinet", embedding=json.dumps(vector))
    second = add_memory(file, "the staging cluster runs in a region", embedding=pack_vector(vector))
    add_memory(file, "a row with no vector", sourceIds=json.dumps([first, second]), tier="semantic")
    chunk = MemoryBase.metadata.tables["session_memory_chunk"]
    insert_row(file, chunk, memoryId=first, text="the deploy key", embedding=pack_vector(vector))
    relation = MemoryBase.metadata.tables["memory_relation"]
    insert_row(file, relation, sourceMemoryIds=json.dumps([second]))


def snapshot(file: Path) -> dict[str, Any]:
    """Each value with its storage class, each object of the table and two searches."""
    columns = [row[1] for row in run_sql(file, "PRAGMA table_xinfo(session_memory)")]
    values = ", ".join(f'"{name}", typeof("{name}")' for name in columns)
    matches = "SELECT rowid FROM session_memory_fts WHERE session_memory_fts MATCH ? ORDER BY rowid"
    return {
        "columns": run_sql(file, "PRAGMA table_xinfo(session_memory)"),
        "rows": run_sql(file, f"SELECT {values} FROM session_memory ORDER BY id"),
        "objects": run_sql(
            file,
            "SELECT type, name, sql FROM sqlite_master "
            "WHERE name != 'session_memory' AND type IN ('index', 'trigger', 'view') ORDER BY name",
        ),
        "search": [run_sql(file, matches, (word,)) for word in ("deploy", "cluster", "row")],
        "chunks": run_sql(file, "SELECT * FROM session_memory_chunk ORDER BY id"),
        "relations": run_sql(file, "SELECT * FROM memory_relation ORDER BY id"),
    }
