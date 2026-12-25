"""Write and read API of the subagent turn-facts run ledger.

One row is one processed subagent run and one mode, and the row is also the stage's done marker.
Plain values go in and out. Every read is scoped by owner, except ``hidden_run_user_ids``, which
lists the owners for the purge command. Callers own the transaction boundary.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import batched
from typing import Any, Final, cast

from sqlalchemy import ColumnElement, CursorResult, Select, and_, delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import SubagentTurnFactRun as Row
from ..shared.platform.clock import now_iso

HIDDEN_ARMS: Final = ("shadow", "holdout")
_UNIQUE_KEY: Final = ["reportId", "mode"]
_ID_CHUNK: Final = 500


async def insert_run(session: AsyncSession, row: Mapping[str, Any]) -> bool:
    """Insert *row* and return True, or return False when its (reportId, mode) already exists."""
    insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
    statement = (
        insert(Row)
        .values({"createdAt": now_iso(), **row})
        .on_conflict_do_nothing(index_elements=_UNIQUE_KEY)
    )
    return cast(CursorResult[Any], await session.execute(statement)).rowcount == 1


async def run_exists(session: AsyncSession, user_id: str, report_id: int, mode: str) -> bool:
    stmt = select(Row.id).where(Row.userId == user_id, Row.reportId == report_id, Row.mode == mode)
    return (await session.execute(stmt.limit(1))).first() is not None


async def count_by_user(session: AsyncSession, user_id: str) -> int:
    stmt = select(func.count()).select_from(Row).where(Row.userId == user_id)
    return (await session.execute(stmt)).scalar_one()


async def report_ids_for_mode(session: AsyncSession, user_id: str, mode: str) -> set[int]:
    """The report ids of the user that have a run row for *mode*, in one read."""
    stmt = select(Row.reportId).where(Row.userId == user_id, Row.mode == mode)
    return set((await session.scalars(stmt)).all())


async def cost_stats(session: AsyncSession, user_id: str, mode: str) -> tuple[int, float]:
    """``(row count, average costUsd)`` of the user's paid runs (``ok`` or ``no_items``) for *mode*."""
    stmt = select(func.count(), func.coalesce(func.avg(Row.costUsd), 0.0)).where(
        Row.userId == user_id, Row.mode == mode, Row.status.in_(("ok", "no_items"))
    )
    count, average = (await session.execute(stmt)).one()
    return int(count), float(average)


async def hidden_run_user_ids(session: AsyncSession) -> list[str]:
    """The owners that have a hidden-arm run row, in order. This read spans owners."""
    stmt = select(Row.userId).where(Row.arm.in_(HIDDEN_ARMS)).distinct().order_by(Row.userId)
    return list((await session.scalars(stmt)).all())


async def hidden_report_ids(session: AsyncSession, user_id: str) -> set[int]:
    """Report ids whose hidden rows a purge may delete: a hidden-arm run row and no ``on`` row.

    A report with an ``on`` run row may own live rows. A live row that a retirement closed with no
    recorded successor looks like a hidden row, so a purge leaves every row of such a report alone.
    """
    hidden = select(Row.reportId).where(Row.userId == user_id, Row.arm.in_(HIDDEN_ARMS))
    live = select(Row.reportId).where(Row.userId == user_id, Row.arm == "on")
    return set((await session.scalars(hidden.where(Row.reportId.not_in(live)))).all())


async def delete_runs_of_reports(
    session: AsyncSession, user_id: str, report_ids: Sequence[int] | Select[Any]
) -> int:
    """Delete the user's run rows of the reports in *report_ids*. The caller commits.

    ``reportId`` is the id of a ``session_memory`` row. A SQLite file with no table rebuild yet
    (shared/platform/sqlite_ids.py) hands the highest id out again after the row is deleted. A run
    row that outlived its report would then mark a new row as done. These deletes of
    ``agent_reported`` rows call this first, with a subquery of the doomed ids, before the rows go:
    ``session_erasure.remove``, ``delete_by_project`` and ``delete_null_project``. The user purge
    deletes every run row of the user in its own table loop. The other deletes of ``session_memory``
    rows never reach a report row. The retention sweep takes only ``user`` and ``assistant`` rows of
    the working and episodic tiers, the knowledge path delete takes only documents, and the
    hidden-row delete takes only derived rows.
    """
    result = await session.execute(
        delete(Row).where(Row.userId == user_id, Row.reportId.in_(report_ids))
    )
    return cast(CursorResult[Any], result).rowcount or 0


def _hidden_runs_clause(user_id: str, report_ids: Sequence[int]) -> ColumnElement[bool]:
    return and_(Row.userId == user_id, Row.reportId.in_(report_ids), Row.arm.in_(HIDDEN_ARMS))


async def count_hidden_runs(session: AsyncSession, user_id: str, report_ids: Sequence[int]) -> int:
    total = 0
    for chunk in batched(sorted(report_ids), _ID_CHUNK):
        stmt = select(func.count()).where(_hidden_runs_clause(user_id, chunk))
        total += (await session.execute(stmt)).scalar_one()
    return total


async def delete_hidden_runs(session: AsyncSession, user_id: str, report_ids: Sequence[int]) -> int:
    """Delete the hidden-arm run rows of *report_ids*. Never touches an ``on`` row. Caller commits."""
    deleted = 0
    for chunk in batched(sorted(report_ids), _ID_CHUNK):
        result = await session.execute(delete(Row).where(_hidden_runs_clause(user_id, chunk)))
        deleted += cast(CursorResult[Any], result).rowcount or 0
    return deleted
