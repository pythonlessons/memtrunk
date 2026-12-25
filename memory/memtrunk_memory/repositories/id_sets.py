"""Queries over large sets of row ids and over the stored JSON source lists.

asyncpg refuses a statement with more than 32767 bind parameters. A set that grows with a session
therefore goes into a statement as one parameter.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Collection, Sequence
from itertools import batched
from typing import Any, Final

from sqlalchemy import JSON, Integer, Select, String, bindparam, case, cast, func, select, true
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


def naming(
    session: AsyncSession,
    id_column: InstrumentedAttribute[int],
    list_column: InstrumentedAttribute[list[Any] | None],
    ids: Collection[int],
) -> Select[tuple[int]]:
    """Select *id_column* of each row whose JSON list in *list_column* holds one of *ids*.

    The list is a table of the FROM clause, so PostgreSQL can join it with the id set. A subquery
    for each row would read a set that does not fit in ``work_mem`` again for each element. The
    elements are compared as text, so no value of a list can make a cast fail.
    """
    if session.get_bind().dialect.name == "postgresql":
        array = case((func.json_typeof(list_column) == "array", list_column), else_=cast([], JSON))
        elements = func.json_array_elements(array).table_valued("value")
    else:
        elements = func.json_each(list_column).table_valued("value")
    wanted = select(cast(_values(session, ids), String))
    matched = cast(elements.c.value, String).in_(wanted)
    return select(id_column).join(elements, true()).where(matched).distinct()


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
