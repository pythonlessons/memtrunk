"""The data copy matches the schema a gateway source holds, table by table and column by column.

A gateway source has exactly what the baseline revision builds. A table or column that a later
revision adds exists only in the target, so it must sit in ``TARGET_ONLY_TABLES`` or
``TARGET_ONLY_COLUMNS``. The SQLite suite builds its schema from the models and cannot see a
missing entry. Only a PostgreSQL copy from a real source fails, so this test compares the copy
lists with the replayed baseline and needs no database.
"""

from __future__ import annotations

import sqlalchemy as sa

from memtrunk_memory.shared import data_migration as dm
from memtrunk_memory.shared.models import MemoryBase
from tests.test_migration_nullability_matches_models import replay_history

_BASELINE = "0001_memory_baseline"


def _source_schema() -> sa.MetaData:
    return replay_history(through=_BASELINE)


def coverage_gaps(source: sa.MetaData) -> list[str]:
    """Every way the copy lists disagree with the tables and columns that *source* holds.

    The baseline adds each ``vector`` column with raw DDL that the replay cannot see, so those
    columns are left out. The live PostgreSQL copy test covers them.
    """
    held_tables = set(source.tables) - {dm.MARKER_TABLE}
    copied = {table.name: table for table in dm.COPIED_TABLES}
    gaps = [f"{name}: copied, but a source lacks the table" for name in copied.keys() - held_tables]
    gaps += [
        f"{name}: a source holds it, but it is not copied" for name in held_tables - copied.keys()
    ]
    for name in copied.keys() & held_tables:
        held = {column.name for column in source.tables[name].columns}
        read = set(dm._copy_columns(copied[name])) - dm._vector_columns(copied[name])
        gaps += [f"{name}.{column}: read, but a source lacks the column" for column in read - held]
        gaps += [
            f"{name}.{column}: a source holds it, but it is never read" for column in held - read
        ]
    return sorted(gaps)


def test_the_copy_lists_match_the_schema_a_gateway_source_holds() -> None:
    assert coverage_gaps(_source_schema()) == []


def test_every_target_only_entry_names_a_real_model_column_of_a_copied_table() -> None:
    copied = {table.name for table in dm.COPIED_TABLES}
    stale = sorted(
        (table, column)
        for table, column in dm.TARGET_ONLY_COLUMNS
        if table not in copied or column not in MemoryBase.metadata.tables[table].c
    )
    assert stale == []


def test_the_tables_and_the_columns_of_revisions_0013_to_0016_are_target_only() -> None:
    assert {"memory_dedup_label", "session_memory_archive"} <= dm.TARGET_ONLY_TABLES
    assert {
        ("memory_injection_event", "inblockDedup"),
        ("memory_injection_event", "subagentRecallMode"),
        ("memory_injection_event", "recallOrigin"),
    } <= dm.TARGET_ONLY_COLUMNS
    assert not {"memory_dedup_label", "session_memory_archive"} & {t.name for t in dm.COPIED_TABLES}


def test_the_subagent_run_ledger_is_target_only() -> None:
    assert "subagent_turn_fact_run" in dm.TARGET_ONLY_TABLES
    assert "subagent_turn_fact_run" not in {t.name for t in dm.COPIED_TABLES}


def test_a_table_missing_from_the_target_only_list_is_reported(monkeypatch) -> None:
    table = MemoryBase.metadata.tables["memory_dedup_label"]
    monkeypatch.setattr(dm, "COPIED_TABLES", (*dm.COPIED_TABLES, table))
    assert coverage_gaps(_source_schema()) == [
        "memory_dedup_label: copied, but a source lacks the table"
    ]


def test_a_column_missing_from_the_target_only_list_is_reported(monkeypatch) -> None:
    entry = ("memory_injection_event", "inblockDedup")
    monkeypatch.setattr(dm, "TARGET_ONLY_COLUMNS", dm.TARGET_ONLY_COLUMNS - {entry})
    assert coverage_gaps(_source_schema()) == [
        "memory_injection_event.inblockDedup: read, but a source lacks the column"
    ]


def test_a_source_table_left_out_of_the_copy_is_reported(monkeypatch) -> None:
    first, *rest = dm.COPIED_TABLES
    monkeypatch.setattr(dm, "COPIED_TABLES", tuple(rest))
    assert coverage_gaps(_source_schema()) == [
        f"{first.name}: a source holds it, but it is not copied"
    ]
