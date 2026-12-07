"""The data copy never reads a column the gateway source cannot hold.

The SQLite harness cannot see a column missing from ``TARGET_ONLY_COLUMNS``: only a PostgreSQL copy
from a gateway database that predates the column would fail. This pins the exclusion on the
column-selection function itself.
"""

from __future__ import annotations

import pytest

from memtrunk_memory.shared.data_migration import (
    COPIED_TABLES,
    TARGET_ONLY_COLUMNS,
    _copy_columns,
    _copy_window_ddl,
)
from memtrunk_memory.shared.models import MemoryBase

_SAMPLING_COLUMNS = (
    ("memory_usefulness_judgement", "samplingDesign"),
    ("memory_usefulness_label", "poolEligible"),
)


@pytest.mark.parametrize(("table_name", "column"), _SAMPLING_COLUMNS)
def test_the_sampling_design_columns_are_target_only(table_name: str, column: str) -> None:
    table = MemoryBase.metadata.tables[table_name]
    assert column in table.c
    assert (table_name, column) in TARGET_ONLY_COLUMNS
    assert column not in _copy_columns(table)


_EXTENDED_FIELD_COLUMNS = (
    ("memory_usefulness_label", "value"),
    ("memory_usefulness_label", "alreadyKnown"),
    ("memory_usefulness_label", "usefulShare"),
    ("memory_usefulness_label", "possiblyOutdated"),
    ("memory_usefulness_label", "hasDuplicate"),
    ("memory_usefulness_label", "duplicateOfMemoryId"),
    ("memory_usefulness_judgement", "blockEffect"),
)


@pytest.mark.parametrize(("table_name", "column"), _EXTENDED_FIELD_COLUMNS)
def test_the_extended_judge_columns_are_target_only(table_name: str, column: str) -> None:
    table = MemoryBase.metadata.tables[table_name]
    assert column in table.c
    assert (table_name, column) in TARGET_ONLY_COLUMNS
    assert column not in _copy_columns(table)


def test_the_extended_judge_columns_are_the_only_ones_left_out_of_the_two_tables() -> None:
    for table_name in ("memory_usefulness_label", "memory_usefulness_judgement"):
        table = MemoryBase.metadata.tables[table_name]
        left_out = {column for name, column in TARGET_ONLY_COLUMNS if name == table_name}
        assert set(_copy_columns(table)) == {c.name for c in table.c} - left_out
    assert len(_EXTENDED_FIELD_COLUMNS) == 7


def test_the_session_memory_agent_id_column_is_target_only() -> None:
    table = MemoryBase.metadata.tables["session_memory"]
    assert "agentId" in table.c
    assert ("session_memory", "agentId") in TARGET_ONLY_COLUMNS
    assert "agentId" not in _copy_columns(table)


_JUDGE_STATE_COLUMNS = frozenset(
    {
        ("memory_principal_project", "judgeAdminValue"),
        ("memory_principal_project", "judgeEnabled"),
        ("memory_principal_project", "judgeDisabled"),
        ("memory_principal_project", "judgeGrantedAt"),
    }
)


def test_the_judge_state_columns_are_target_only() -> None:
    table = MemoryBase.metadata.tables["memory_principal_project"]
    names = {column for _table, column in _JUDGE_STATE_COLUMNS}
    assert names <= {c.name for c in table.c}
    assert _JUDGE_STATE_COLUMNS <= TARGET_ONLY_COLUMNS
    assert set(_copy_columns(table)) == {c.name for c in table.c} - names


def test_the_staging_table_selects_only_the_copied_columns() -> None:
    table = MemoryBase.metadata.tables["memory_principal_project"]
    ddl = _copy_window_ddl(table)
    columns = ", ".join(f'"{c}"' for c in _copy_columns(table))
    assert ddl == (
        "CREATE TEMP TABLE memory_copy_window ON COMMIT DROP AS "
        f'SELECT {columns} FROM "memory_principal_project" WITH NO DATA'
    )
    assert "LIKE" not in ddl
    assert not any(f'"{column}"' in ddl for _table, column in _JUDGE_STATE_COLUMNS)


@pytest.mark.parametrize("table", COPIED_TABLES, ids=lambda t: t.name)
def test_the_staging_table_never_names_a_target_only_column(table) -> None:
    ddl = _copy_window_ddl(table)
    assert not any(
        f'"{column}"' in ddl for name, column in TARGET_ONLY_COLUMNS if name == table.name
    )
