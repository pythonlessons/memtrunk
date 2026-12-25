"""Queries over large sets of row ids and over the stored JSON source lists.

asyncpg refuses a statement with more than 32767 bind parameters. A set that grows with a session
therefore goes into a statement as one parameter.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Collection, Sequence
from itertools import batched
from typing import Any, Final

from sqlalchemy import (
    JSON,
    Integer,
    Select,
    String,
    any_,
    bindparam,
    case,
    cast,
    func,
    select,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute

PAGE_IDS: Final = 5000  # the ids of one statement of ``list_pages``
PAGE_CHARS: Final = 320_000  # the text of the lists of one page


def _values(session: AsyncSession, ids: Collection[int]) -> Any:
    if session.get_bind().dialect.name == "postgresql":
        array = cast(bindparam(None, list(ids), type_=ARRAY(Integer)), ARRAY(Integer))
        return func.unnest(array).column_valued()
    return func.json_each(json.dumps(list(ids))).table_valued("value").c.value


def id_select(session: AsyncSession, ids: Collection[int]) -> Select[tuple[int]]:
    """Select each of *ids*. The whole set is one bind parameter."""
    return select(_values(session, ids))


async def plan_with_values(session: AsyncSession) -> None:
    """Plan each later statement of this transaction with its bound values, on PostgreSQL only.

    A connection that keeps prepared statements can run a generic plan from the sixth run of one
    statement. An id set is then a parameter: PostgreSQL does not hash it and assumes a few
    elements.
    """
    if session.get_bind().dialect.name == "postgresql":
        await session.execute(text("SET LOCAL plan_cache_mode = force_custom_plan"))


def naming(
    session: AsyncSession,
    id_column: InstrumentedAttribute[int],
    list_column: InstrumentedAttribute[list[Any] | None],
    ids: Collection[int],
) -> Select[tuple[int]]:
    """Select *id_column* of each row whose JSON list in *list_column* holds one of *ids*. The
    elements are compared as text, so no value of a list can make a cast fail.

    On PostgreSQL the set is an array and not a join. With ``plan_with_values``, PostgreSQL 14 and
    newer hashes the array one time for each statement. It can read a joined set again for each
    row, when the set does not fit in ``work_mem`` or the statistics are old.
    """
    if session.get_bind().dialect.name == "postgresql":
        array = case((func.json_typeof(list_column) == "array", list_column), else_=cast([], JSON))
        elements = func.json_array_elements(array).table_valued("value")
        texts = bindparam(None, [str(row_id) for row_id in ids], type_=ARRAY(String))
        matched = cast(elements.c.value, String) == any_(cast(texts, ARRAY(String)))
    else:
        elements = func.json_each(list_column).table_valued("value")
        matched = cast(elements.c.value, String).in_(select(cast(_values(session, ids), String)))
    return (
        select(id_column).join(elements, true()).where(list_column.is_not(None), matched).distinct()
    )


async def list_pages(
    session: AsyncSession,
    id_column: InstrumentedAttribute[int],
    list_column: InstrumentedAttribute[list[Any] | None],
    ids: Collection[int],
    *extra: InstrumentedAttribute[Any],
) -> AsyncIterator[Sequence[Any]]:
    """Read the rows ``(id, list, *extra)`` of *ids* that hold a list, one page at a time.

    A page holds at most ``PAGE_CHARS`` characters of list text, and at least one row. So a caller
    never holds all the lists.
    """
    for chunk in batched(sorted(ids), PAGE_IDS):
        statement = (
            select(id_column, func.length(cast(list_column, String)))
            .where(id_column.in_(id_select(session, chunk)), list_column.is_not(None))
            .order_by(id_column)
        )
        pages: list[list[int]] = []
        size = 0
        for row_id, length in await session.execute(statement):
            if not pages or size + length > PAGE_CHARS:
                pages.append([])
                size = 0
            pages[-1].append(row_id)
            size += length
        for page in pages:
            statement = select(id_column, list_column, *extra)
            yield (
                await session.execute(statement.where(id_column.in_(id_select(session, page))))
            ).all()
