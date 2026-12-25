"""An existing SQLite file gets a ``session_memory`` that never uses a deleted id again."""

from __future__ import annotations

import re
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory import __main__ as cli
from memtrunk_memory.repositories.label_stat import MEMORY_SCOPE_KINDS
from memtrunk_memory.shared.models import MemoryBase
from memtrunk_memory.shared.platform import sqlite_ids
from memtrunk_memory.shared.platform.migrations import run_memory_migrations_upgrade_head
from tests.settings_support import reset_settings_caches
from tests.sqlite_old_file_support import (
    add_memory,
    fill_old_file,
    insert_row,
    make_old_file,
    run_sql,
    snapshot,
    table_sql,
)

_ID_NAME = re.compile(r"memory\w*ids?$|^(source|candidate|rendered|pool|feature)ids?$", re.I)
_ID_NAMES = ("digestId", "reportId", "supersededBy", "inblockDedup")
# These name a row of memory_relation and a summarizer candidate.
_NOT_A_MEMORY = {("memory_relation", "supersededBy"), ("memory_agent_report", "candidateId")}
_ID_COLUMNS = sorted(
    (table.name, column.name)
    for table in MemoryBase.metadata.sorted_tables
    for column in table.columns
    if (_ID_NAME.search(column.name) or column.name in _ID_NAMES)
    and (table.name, column.name) not in _NOT_A_MEMORY
)


@pytest.fixture
def old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    file = tmp_path / "memory.db"
    make_old_file(file, monkeypatch)
    return file


@pytest.fixture
def warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    lines: list[str] = []
    monkeypatch.setattr(sqlite_ids.logger, "warn", lambda line, **_: lines.append(line))
    return lines


def _is_rebuilt(file: Path) -> bool:
    return "PRIMARY KEY AUTOINCREMENT" in table_sql(file)


def test_a_new_file_needs_no_rebuild(tmp_path, monkeypatch) -> None:
    file = tmp_path / "new.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
    reset_settings_caches()
    monkeypatch.setattr(sqlite_ids, "_replace_table", lambda _: pytest.fail("a rebuild ran"))
    run_memory_migrations_upgrade_head()
    assert _is_rebuilt(file)
    top = add_memory(file)
    run_sql(file, "DELETE FROM session_memory")

    run_memory_migrations_upgrade_head()

    assert add_memory(file) == top + 1


def test_a_rebuilt_file_needs_no_write_lock(old_file, warnings, monkeypatch) -> None:
    run_memory_migrations_upgrade_head()
    monkeypatch.setattr(sqlite_ids, "_START_BUSY_TIMEOUT_SEC", 0.05)

    with closing(sqlite3.connect(old_file, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        sqlite_ids.rebuild_session_memory(str(old_file), any_size=False)
        other.execute("ROLLBACK")

    assert warnings == []


def test_the_rebuild_keeps_every_value_object_and_search_result(old_file, warnings) -> None:
    fill_old_file(old_file)
    before = snapshot(old_file)
    assert before["search"][0] == [(1,)]

    run_memory_migrations_upgrade_head()

    assert _is_rebuilt(old_file) and warnings == []
    assert snapshot(old_file) == before
    assert run_sql(old_file, "PRAGMA integrity_check") == [("ok",)]
    check = "INSERT INTO session_memory_fts(session_memory_fts, rank) VALUES ('integrity-check', 1)"
    run_sql(old_file, check)
    new = add_memory(old_file, "a later walrus")
    matches = "SELECT rowid FROM session_memory_fts WHERE session_memory_fts MATCH 'walrus'"
    assert run_sql(old_file, matches) == [(new,)]
    run_sql(old_file, "UPDATE session_memory SET content = 'a heron' WHERE id = ?", (new,))
    assert run_sql(old_file, matches) == []
    run_sql(old_file, check)


def test_the_rebuild_keeps_what_the_models_do_not_know(old_file, warnings) -> None:
    fill_old_file(old_file)
    for statement in (
        "ALTER TABLE session_memory ADD COLUMN \"local note\" TEXT DEFAULT 'none'",
        "ALTER TABLE session_memory ADD COLUMN size INTEGER "
        "GENERATED ALWAYS AS (length(content)) VIRTUAL",
        'CREATE INDEX ix_local ON session_memory ("local note")',
        "CREATE TABLE local_log (memory INTEGER)",
        "CREATE TRIGGER local_trigger AFTER INSERT ON session_memory "
        "BEGIN INSERT INTO local_log VALUES (new.id); END",
        "CREATE VIEW local_view AS SELECT id, content FROM session_memory",
        "CREATE TRIGGER local_other AFTER INSERT ON local_log "
        "BEGIN UPDATE session_memory SET importance = 0.5 WHERE id = new.memory; END",
        "UPDATE session_memory SET \"local note\" = 'kept' WHERE id = 1",
    ):
        run_sql(old_file, statement)
    before = snapshot(old_file)
    view = run_sql(old_file, "SELECT * FROM local_view ORDER BY id")

    run_memory_migrations_upgrade_head()

    assert _is_rebuilt(old_file) and warnings == []
    assert snapshot(old_file) == before
    assert run_sql(old_file, "SELECT * FROM local_view ORDER BY id") == view
    new = add_memory(old_file)
    assert run_sql(old_file, "SELECT memory FROM local_log") == [(new,)]
    statement = "SELECT importance FROM session_memory WHERE id = ?"
    assert run_sql(old_file, statement, (new,)) == [(0.5,)]


def test_a_foreign_key_of_another_table_deletes_nothing(old_file, monkeypatch) -> None:
    fill_old_file(old_file)
    run_sql(
        old_file,
        "CREATE TABLE local_child "
        "(memory INTEGER REFERENCES session_memory (id) ON DELETE CASCADE)",
    )
    run_sql(old_file, "INSERT INTO local_child VALUES (1)")
    connect = sqlite3.connect

    def with_foreign_keys(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = connect(*args, **kwargs)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    with monkeypatch.context() as patched:
        patched.setattr(sqlite3, "connect", with_foreign_keys)
        sqlite_ids.rebuild_session_memory(str(old_file), any_size=True)

    assert _is_rebuilt(old_file)
    assert run_sql(old_file, "SELECT memory FROM local_child") == [(1,)]


def test_the_old_table_leaves_no_copy_of_a_row_in_the_file(old_file) -> None:
    for n in range(200):
        add_memory(old_file, f"Zebra-Quartz-Marker {n} " + "filler " * 40)

    run_memory_migrations_upgrade_head()

    run_sql(old_file, "PRAGMA wal_checkpoint(TRUNCATE)")
    assert old_file.read_bytes().count(b"Zebra-Quartz-Marker") == 200


def test_no_deleted_id_is_used_again_also_after_a_restart(old_file) -> None:
    fill_old_file(old_file)
    run_memory_migrations_upgrade_head()
    run_sql(old_file, "DELETE FROM session_memory WHERE id = 3")
    assert add_memory(old_file) == 4
    run_sql(old_file, "DELETE FROM session_memory")

    run_memory_migrations_upgrade_head()

    assert add_memory(old_file) == 5


def test_the_id_column_census_finds_the_columns() -> None:
    assert len(_ID_COLUMNS) == 29


@pytest.mark.parametrize(("table", "column"), _ID_COLUMNS, ids=[".".join(c) for c in _ID_COLUMNS])
def test_the_sequence_starts_above_an_id_that_only_a_reference_names(
    old_file, table: str, column: str
) -> None:
    add_memory(old_file)
    model = MemoryBase.metadata.tables[table]
    if column == "inblockDedup":
        value: Any = '{"v": 1, "t": 0.9, "dropped": [[500, 1, 0.99]]}'
    elif model.columns[column].type.python_type in (list, dict):
        value = "[1, 500]"
    else:
        value = 500
    insert_row(old_file, model, **{column: value})
    live = run_sql(old_file, "SELECT max(id) FROM session_memory")[0][0]

    run_memory_migrations_upgrade_head()

    assert live < 500
    assert add_memory(old_file) == 501


@pytest.mark.parametrize("scope", MEMORY_SCOPE_KINDS)
def test_a_label_row_of_a_memory_scope_names_its_id(old_file, scope: str) -> None:
    stat = MemoryBase.metadata.tables["memory_label_stat"]
    insert_row(old_file, stat, scopeKind=scope, scopeKey="500", count=1, lastSeenAt="x")
    insert_row(old_file, stat, scopeKind="project", scopeKey="900", count=1, lastSeenAt="x")

    run_memory_migrations_upgrade_head()

    assert add_memory(old_file) == 501


def test_a_value_that_names_no_row_is_ignored(old_file, warnings) -> None:
    add_memory(old_file)
    values = '["700", 700.5, 700.0, -700, 0, 2147483648, null, [], {"a": "700"}]'
    for source in (values, "not json", '"700"', "null", b"\x01\x02"):
        add_memory(old_file, sourceIds=source)
    concept = MemoryBase.metadata.tables["memory_concept"]
    for memory_id in ("seven", 700.5, -700, 0, 2147483648):
        insert_row(old_file, concept, memoryId=memory_id)
    stat = MemoryBase.metadata.tables["memory_label_stat"]
    for key in ("700x", "-700", "7.5", ""):
        insert_row(old_file, stat, scopeKind="memory", scopeKey=key, count=1, lastSeenAt="x")
    live = run_sql(old_file, "SELECT max(id) FROM session_memory")[0][0]

    run_memory_migrations_upgrade_head()

    assert _is_rebuilt(old_file) and warnings == []
    assert add_memory(old_file) == live + 1


@pytest.mark.parametrize(
    ("named", "expected"),
    [(2**30, 2**30 + 1), (2**30 + 1, 2), (2**31 - 1, 2)],
    ids=["at-the-limit", "above-the-limit", "the-highest-id"],
)
def test_a_damaged_very_high_id_leaves_room_for_new_rows(
    old_file, warnings, named: int, expected: int
) -> None:
    add_memory(old_file)
    insert_row(old_file, MemoryBase.metadata.tables["memory_concept"], memoryId=named)

    run_memory_migrations_upgrade_head()

    assert add_memory(old_file) == expected
    assert [line.startswith("1 stored memory ids") for line in warnings] == [True] * (named > 2**30)


@pytest.mark.parametrize("referenced", [False, True], ids=["no-reference", "a-reference"])
def test_an_empty_old_file_gets_the_rebuild(old_file, referenced: bool) -> None:
    if referenced:
        insert_row(old_file, MemoryBase.metadata.tables["memory_concept"], memoryId=500)

    run_memory_migrations_upgrade_head()

    assert _is_rebuilt(old_file)
    assert add_memory(old_file) == (501 if referenced else 1)


def _stop_the_rebuild(conn: sqlite3.Connection) -> None:
    raise sqlite3.OperationalError("disk is full")


@pytest.mark.parametrize("any_size", [False, True], ids=["start", "upgrade"])
def test_an_interrupted_rebuild_rolls_back_and_the_next_run_finishes(
    old_file, warnings, monkeypatch, any_size: bool
) -> None:
    fill_old_file(old_file)
    before = snapshot(old_file), table_sql(old_file)
    with monkeypatch.context() as broken:
        broken.setattr(sqlite_ids, "_start_above_the_known_ids", _stop_the_rebuild)
        if any_size:
            with pytest.raises(sqlite3.OperationalError):
                sqlite_ids.rebuild_session_memory(str(old_file), any_size=True)
        else:
            run_memory_migrations_upgrade_head()
            assert len(warnings) == 1 and "OperationalError" in warnings[0]

    assert (snapshot(old_file), table_sql(old_file)) == before
    assert run_sql(old_file, "SELECT name FROM sqlite_master WHERE name LIKE '%rebuilt%'") == []

    run_memory_migrations_upgrade_head()

    assert _is_rebuilt(old_file) and snapshot(old_file) == before[0]


def test_a_locked_file_stays_and_the_start_goes_on(old_file, warnings, monkeypatch) -> None:
    fill_old_file(old_file)
    monkeypatch.setattr(sqlite_ids, "_START_BUSY_TIMEOUT_SEC", 0.05)
    with closing(sqlite3.connect(old_file, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        run_memory_migrations_upgrade_head()
        other.execute("ROLLBACK")

    assert not _is_rebuilt(old_file)
    assert len(warnings) == 1 and "OperationalError" in warnings[0]

    run_memory_migrations_upgrade_head()

    assert _is_rebuilt(old_file)


def test_two_processes_that_see_the_old_table_rebuild_it_one_time(
    old_file, warnings, monkeypatch
) -> None:
    fill_old_file(old_file)
    both_read = threading.Barrier(2, timeout=30)
    seen = threading.local()
    real_check, real_replace = sqlite_ids._reuses_ids, sqlite_ids._replace_table
    rebuilds: list[int] = []

    def check(conn: sqlite3.Connection) -> bool:
        found = real_check(conn)
        if not getattr(seen, "first", False):
            seen.first = True
            both_read.wait()
        return found

    def replace(conn: sqlite3.Connection) -> None:
        rebuilds.append(1)
        real_replace(conn)

    monkeypatch.setattr(sqlite_ids, "_reuses_ids", check)
    monkeypatch.setattr(sqlite_ids, "_replace_table", replace)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            sqlite_ids.rebuild_session_memory(str(old_file), any_size=True)
        except BaseException as exc:  # noqa: BLE001 - the thread hands the failure to the test
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert errors == [] and warnings == []
    assert rebuilds == [1] and _is_rebuilt(old_file)


def test_a_large_file_waits_for_db_upgrade(old_file, warnings, monkeypatch, capsys) -> None:
    fill_old_file(old_file)
    monkeypatch.setattr(sqlite_ids, "_START_MAX_BYTES", 1024)
    before = snapshot(old_file)

    run_memory_migrations_upgrade_head()

    assert not _is_rebuilt(old_file)
    assert len(warnings) == 1 and "db upgrade" in warnings[0] and "\n" not in warnings[0]
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["db", "upgrade"])
    assert exit_info.value.code == 0
    assert _is_rebuilt(old_file) and len(warnings) == 1
    assert snapshot(old_file)["search"] == before["search"]


def test_a_start_leaves_a_file_above_4_mb(old_file, warnings) -> None:
    for _ in range(50):
        add_memory(old_file, "filler " * 14_000)
    run_sql(old_file, "PRAGMA wal_checkpoint(TRUNCATE)")
    assert 4 * 1024 * 1024 < old_file.stat().st_size < 8 * 1024 * 1024

    run_memory_migrations_upgrade_head()

    assert not _is_rebuilt(old_file) and len(warnings) == 1


def test_a_wal_file_is_rebuilt_while_a_reader_is_open(old_file, warnings) -> None:
    fill_old_file(old_file)
    assert run_sql(old_file, "PRAGMA journal_mode") == [("wal",)]
    rows = "SELECT id, content FROM session_memory ORDER BY id"
    with closing(sqlite3.connect(old_file, isolation_level=None)) as reader:
        reader.execute("BEGIN")
        before = reader.execute(rows).fetchall()

        run_memory_migrations_upgrade_head()

        assert _is_rebuilt(old_file) and warnings == []
        assert reader.execute(rows).fetchall() == before
        reader.execute("COMMIT")
        assert reader.execute(rows).fetchall() == before
        reader.execute("DELETE FROM session_memory WHERE id = 3")
    assert add_memory(old_file) == 4


def test_a_file_of_an_earlier_release_gets_its_new_tables_before_the_rebuild(
    old_file, warnings
) -> None:
    fill_old_file(old_file)
    run_sql(old_file, "DROP TABLE subagent_turn_fact_run")
    run_sql(old_file, 'ALTER TABLE session_memory DROP COLUMN "agentReportAt"')

    run_memory_migrations_upgrade_head()

    assert _is_rebuilt(old_file) and warnings == []
    columns = [row[1] for row in run_sql(old_file, "PRAGMA table_info(session_memory)")]
    assert "agentReportAt" in columns
    assert add_memory(old_file) == 4


@pytest.mark.parametrize("analyzed", [True, False], ids=["analyzed", "not-analyzed"])
def test_the_rebuild_keeps_the_statistics_of_analyze(old_file, analyzed: bool) -> None:
    fill_old_file(old_file)
    if analyzed:
        run_sql(old_file, "ANALYZE")

    def statistics() -> list[tuple[Any, ...]] | None:
        if not run_sql(old_file, "SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'"):
            return None
        columns = "SELECT idx, stat FROM sqlite_stat1 WHERE tbl = 'session_memory' ORDER BY idx"
        return run_sql(old_file, columns)

    before = statistics()
    assert bool(before) == analyzed

    run_memory_migrations_upgrade_head()

    assert _is_rebuilt(old_file) and statistics() == before


def test_db_upgrade_reports_a_file_that_it_cannot_rebuild(old_file, monkeypatch, capsys) -> None:
    monkeypatch.setattr(sqlite_ids, "_UPGRADE_BUSY_TIMEOUT_SEC", 0.05)
    with closing(sqlite3.connect(old_file, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(SystemExit) as exit_info:
            cli.main(["db", "upgrade"])
        other.execute("ROLLBACK")

    assert exit_info.value.code == 1
    message = capsys.readouterr().err
    assert "could not be rebuilt (OperationalError)" in message
    assert "check the free disk space" in message


@pytest.mark.parametrize(
    "layout",
    [
        "id INTEGER PRIMARY KEY, content TEXT",
        "id INTEGER NOT NULL, content TEXT, PRIMARY KEY (id DESC)",
    ],
)
def test_a_table_of_an_unknown_layout_stays(tmp_path, warnings, layout: str) -> None:
    file = tmp_path / "other.db"
    run_sql(file, f"CREATE TABLE session_memory ({layout})")
    run_sql(file, "INSERT INTO session_memory VALUES (1, 'kept')")
    sql = table_sql(file)

    sqlite_ids.rebuild_session_memory(str(file), any_size=True)

    assert table_sql(file) == sql
    assert run_sql(file, "SELECT * FROM session_memory") == [(1, "kept")]
    assert len(warnings) == 1 and "unknown layout" in warnings[0]


def test_a_new_table_with_other_columns_is_rolled_back(old_file, warnings, monkeypatch) -> None:
    fill_old_file(old_file)
    before = snapshot(old_file)
    edit = (re.compile(r'"agentReportAt" VARCHAR'), '"agentReportAt" TEXT')
    monkeypatch.setattr(sqlite_ids, "_EDITS", (*sqlite_ids._EDITS, edit))

    sqlite_ids.rebuild_session_memory(str(old_file), any_size=True)

    assert not _is_rebuilt(old_file) and snapshot(old_file) == before
    assert len(warnings) == 1 and "unknown layout" in warnings[0]


def test_a_database_in_memory_has_no_file_to_rebuild(monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
    reset_settings_caches()
    monkeypatch.setattr(sqlite_ids, "_rebuild", lambda *_: pytest.fail("a rebuild ran"))

    run_memory_migrations_upgrade_head(rebuild_any_size=True)
