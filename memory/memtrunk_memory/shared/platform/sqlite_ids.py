"""Give a SQLite file of an older release memory ids that SQLite never uses again.

Without AUTOINCREMENT, SQLite gives the highest deleted id to the next new row. A stored reference
to the deleted memory then names an unrelated one. ``ALTER TABLE`` cannot add the keyword, so this
module rebuilds ``session_memory`` in one transaction, by the procedure for other schema changes in
https://www.sqlite.org/lang_altertable.html. It starts from the ``CREATE TABLE`` text of the file.
So each column, index and trigger of the file stays, also one that the models do not know.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from typing import Final

from .logs import logger

_TABLE: Final = "session_memory"
_REBUILT: Final = "session_memory_rebuilt"

# Above this size, a start leaves the file to ``db upgrade``, because a recall hook has 3 seconds.
# At a load of about 70, a rebuild of 8 MB took 3.0 to 3.7 s. So the bound is half of that size.
_START_MAX_BYTES: Final = 4 * 1024 * 1024
_START_BUSY_TIMEOUT_SEC: Final = 1.0
_UPGRADE_BUSY_TIMEOUT_SEC: Final = 30.0

_MAX_ID: Final = 2**31 - 1
# A stored id above this one counts as damaged. Without the limit, one damaged value near the
# 31-bit bound leaves no usable id for new rows.
_MAX_REFERENCE: Final = 2**30

# Each column that holds the id of a memory. ``memory_relation.supersededBy`` names a relation.
_ID_COLUMNS: Final = (
    ("session_memory", "supersededBy"),
    ("session_memory_archive", "memoryId"),
    ("session_memory_chunk", "memoryId"),
    ("memory_concept", "memoryId"),
    ("memory_entity_mention", "memoryId"),
    ("memory_agent_report", "memoryId"),
    ("memory_injection_signal", "memoryId"),
    ("memory_usefulness_judgement", "memoryId"),
    ("memory_usefulness_judgement", "digestId"),
    ("memory_usefulness_judgement", "placeboMemoryId"),
    ("memory_usefulness_label", "memoryId"),
    ("memory_usefulness_label", "duplicateOfMemoryId"),
    ("memory_usefulness_crosscheck", "memoryId"),
    ("memory_usefulness_crosscheck", "digestId"),
    ("memory_usefulness_backfill_item", "memoryId"),
    ("memory_usefulness_backfill_item", "digestId"),
    ("memory_dedup_label", "incomingMemoryId"),
    ("memory_dedup_label", "existingMemoryId"),
    ("subagent_turn_fact_run", "reportId"),
)
# JSON columns that hold memory ids, with the path to them.
_ID_LISTS: Final = (
    ("session_memory", "sourceIds", "$"),
    ("memory_relation", "sourceMemoryIds", "$"),
    ("memory_injection_event", "candidateIds", "$"),
    ("memory_injection_event", "renderedIds", "$"),
    ("memory_injection_event", "poolIds", "$"),
    ("memory_injection_event", "inblockDedup", "$.dropped"),
    ("memory_usefulness_judgement", "candidateIds", "$"),
    ("memory_usefulness_judgement", "renderedIds", "$"),
    ("memory_usefulness_judgement", "poolIds", "$"),
    ("memory_usefulness_judgement", "featureIds", "$"),
)
# A label row of these scopes holds a memory id as text.
_LABEL_KEYS: Final = """SELECT CAST("scopeKey" AS INTEGER) AS v FROM memory_label_stat
WHERE "scopeKind" IN ('memory', 'memory.v2') AND "scopeKey" NOT GLOB '*[^0-9]*'"""

_AUTOINCREMENT: Final = re.compile(
    r"\bPRIMARY\s+KEY(\s+(ASC|DESC))?(\s+ON\s+CONFLICT\s+\w+)?\s+AUTOINCREMENT\b", re.IGNORECASE
)
# The text that SQLAlchemy writes for the table, and the change that each part needs. Each pattern
# must match one time, else the layout is unknown.
_EDITS: Final = (
    (re.compile(r'\ACREATE TABLE\s+"?session_memory"?(?=\s*\()'), f"CREATE TABLE {_REBUILT}"),
    (
        re.compile(r'(?<=[(,])(\s*"?id"?\s+INTEGER\s+NOT\s+NULL)(?=\s*,)'),
        r"\1 PRIMARY KEY AUTOINCREMENT",
    ),
    (re.compile(r',\s*PRIMARY\s+KEY\s*\(\s*"?id"?\s*\)'), ""),
)


class _UnknownLayout(Exception):
    """The table of the file has a layout that this module cannot change safely."""


def rebuild_session_memory(database: str, *, any_size: bool) -> None:
    """Rebuild ``session_memory`` of the file *database* when it can still reuse a deleted id.

    A start passes ``any_size=False``. It leaves a large file as it is, and a SQLite error does
    not stop it. ``db upgrade`` passes True, and a SQLite error reaches the caller.
    """
    try:
        _rebuild(database, any_size)
    except _UnknownLayout:
        logger.warn(
            "SQLite can still give a deleted memory id to a new row. The memory table has an "
            "unknown layout, so it stays as it is."
        )
    except sqlite3.Error as exc:
        if any_size:
            raise
        logger.warn(
            f"The rebuild of the memory table did not finish ({type(exc).__name__}). "
            "The next start tries again."
        )


def _rebuild(database: str, any_size: bool) -> None:
    timeout = _UPGRADE_BUSY_TIMEOUT_SEC if any_size else _START_BUSY_TIMEOUT_SEC
    with closing(sqlite3.connect(database, timeout=timeout, isolation_level=None)) as conn:
        if not _reuses_ids(conn):
            return
        if not any_size and _file_bytes(conn) > _START_MAX_BYTES:
            logger.warn(
                "SQLite can still give a deleted memory id to a new row. The file is too large "
                "to rebuild at start. Run `memtrunk db upgrade` or `memtrunk-memory db upgrade`."
            )
            return
        conn.execute("PRAGMA foreign_keys = OFF")
        # A view or a trigger of another table names the memory table. The rename must not edit
        # it, and it must not fail while the table is gone.
        conn.execute("PRAGMA legacy_alter_table = ON")
        # The dropped table holds a copy of each row. Zeroes keep a later erase complete.
        conn.execute("PRAGMA secure_delete = ON")
        # An error before the COMMIT leaves the transaction open, and the close rolls it back.
        conn.execute("BEGIN IMMEDIATE")
        # A second process can rebuild the table before this one gets the write lock.
        if _reuses_ids(conn):
            _replace_table(conn)
        conn.execute("COMMIT")


def _table_sql(conn: sqlite3.Connection) -> str:
    statement = "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?"
    return conn.execute(statement, (_TABLE,)).fetchone()[0]


def _reuses_ids(conn: sqlite3.Connection) -> bool:
    return _AUTOINCREMENT.search(_table_sql(conn)) is None


def _file_bytes(conn: sqlite3.Connection) -> int:
    pages = conn.execute("PRAGMA page_count").fetchone()[0]
    return pages * conn.execute("PRAGMA page_size").fetchone()[0]


def _with_autoincrement(sql: str) -> str:
    for pattern, replacement in _EDITS:
        sql, count = pattern.subn(replacement, sql)
        if count != 1:
            raise _UnknownLayout
    return sql


def _replace_table(conn: sqlite3.Connection) -> None:
    columns = conn.execute(f"PRAGMA table_xinfo({_TABLE})").fetchall()
    create = _with_autoincrement(_table_sql(conn))
    objects = conn.execute(
        "SELECT sql FROM sqlite_master WHERE tbl_name = ? COLLATE NOCASE "
        "AND type IN ('index', 'trigger') AND sql IS NOT NULL ORDER BY rowid",
        (_TABLE,),
    ).fetchall()
    # A generated column (a hidden value of 2 or 3) takes no value.
    stored = [row[1].replace('"', '""') for row in columns if row[6] == 0]
    names = ", ".join(f'"{name}"' for name in stored)
    conn.execute(create)
    conn.execute(f"INSERT INTO {_REBUILT} ({names}) SELECT {names} FROM {_TABLE}")
    conn.execute(f"DROP TABLE {_TABLE}")
    conn.execute(f"ALTER TABLE {_REBUILT} RENAME TO {_TABLE}")
    if conn.execute(f"PRAGMA table_xinfo({_TABLE})").fetchall() != columns:
        raise _UnknownLayout
    for (sql,) in objects:
        conn.execute(sql)
    # The drop of the old table removed the statistics that ANALYZE stored for it.
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'").fetchone():
        conn.execute(f"ANALYZE {_TABLE}")
    _start_above_the_known_ids(conn)


def _start_above_the_known_ids(conn: sqlite3.Connection) -> None:
    """Set the sequence to the highest id that a row has or that a stored reference names."""
    top = max(conn.execute(f"SELECT max(id) FROM {_TABLE}").fetchone()[0] or 0, _named_id(conn))
    conn.execute("DELETE FROM sqlite_sequence WHERE name IN (?, ?)", (_TABLE, _REBUILT))
    conn.execute("INSERT INTO sqlite_sequence (name, seq) VALUES (?, ?)", (_TABLE, top))


def _named_id(conn: sqlite3.Connection) -> int:
    """The highest memory id that a reference names, 0 with none. A value that is not an integer
    from 1 to 2**31-1 names no row. A higher one than ``_MAX_REFERENCE`` counts as damaged."""
    selects = [f'SELECT "{column}" AS v FROM {table}' for table, column in _ID_COLUMNS]
    selects += [
        # json_tree fails on text that is not JSON, so such a value reads as an empty list.
        f"""SELECT e.value AS v FROM {table} AS t, json_tree(CASE WHEN json_valid(t."{column}")
        THEN t."{column}" ELSE '[]' END, '{path}') AS e"""
        for table, column, path in _ID_LISTS
    ]
    selects.append(_LABEL_KEYS)
    highest = damaged = 0
    for select in selects:
        found, above = conn.execute(
            f"SELECT max(CASE WHEN v <= {_MAX_REFERENCE} THEN v END), "
            f"count(CASE WHEN v > {_MAX_REFERENCE} THEN 1 END) FROM ({select}) "
            f"WHERE typeof(v) = 'integer' AND v BETWEEN 1 AND {_MAX_ID}"
        ).fetchone()
        highest, damaged = max(highest, found or 0), damaged + above
    if damaged:
        logger.warn(f"{damaged} stored memory ids are above {_MAX_REFERENCE} and count as damaged.")
    return highest
