"""Fixed-column, owner-predicated memory download queries."""

from typing import Any

from sqlalchemy import LargeBinary, String, case, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import SessionMemory
from .session_memory import not_subagent_hidden

EXPORT_FIELDS = (
    "id",
    "sessionId",
    "project",
    "ts",
    "tier",
    "role",
    "content",
    "importance",
    "concepts",
    "knowledgeType",
    "confidence",
    "isLatest",
    "tvalid",
    "tvalidEnd",
    "originClass",
    "sessionKind",
)
PAGE_SIZE = 100


async def owned_extent(db: AsyncSession, owner: str) -> tuple[int, int]:
    count, high_water = (
        await db.execute(
            select(func.count(SessionMemory.id), func.max(SessionMemory.id)).where(
                SessionMemory.userId == owner, not_subagent_hidden(owner)
            )
        )
    ).one()
    return count, high_water or 0


async def owned_page(
    db: AsyncSession, owner: str, *, after: int, high_water: int, remaining: int
) -> tuple[list[dict[str, Any]], bool]:
    columns = [getattr(SessionMemory, name) for name in EXPORT_FIELDS]
    dialect = db.get_bind().dialect.name
    lengths = [
        func.coalesce(
            func.octet_length(cast(column, String))
            if dialect == "postgresql"
            else func.length(cast(cast(column, String), LargeBinary)),
            0,
        )
        for column in columns
    ]
    page = (
        select(*columns, sum(lengths[1:], lengths[0]).label("raw_bytes"))
        .where(
            SessionMemory.userId == owner,
            not_subagent_hidden(owner),
            SessionMemory.id > after,
            SessionMemory.id <= high_water,
        )
        .order_by(SessionMemory.id)
        .limit(PAGE_SIZE)
        .subquery()
    )
    bounded = select(*page.c, func.sum(page.c.raw_bytes).over().label("page_bytes")).subquery()
    # CASE is evaluated in SQL: an oversized page must never materialize its text in Python.
    result = await db.execute(
        select(
            *[
                case((bounded.c.page_bytes <= remaining, bounded.c[name]), else_=None).label(name)
                for name in EXPORT_FIELDS
            ],
            (bounded.c.page_bytes > remaining).label("oversized"),
        ).order_by(bounded.c.id)
    )
    rows = result.mappings().all()
    if any(row["oversized"] for row in rows):
        return [], True
    return [{name: row[name] for name in EXPORT_FIELDS} for row in rows], False
