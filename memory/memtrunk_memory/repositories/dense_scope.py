"""Pick the plan of a dense search: an exact scan of a narrow scope, else the vector index.

The vector index covers the rows of all users, and PostgreSQL drops the rows of other scopes after
the walk. For a narrow scope that walk visits many rows and still misses near rows.

A capped count estimates the rows of the scope through btree indexes. The count only picks a plan.
It ignores most filters and does not need to be exact. Each search statement keeps every filter,
so a wrong count can cost time and can never show a row of another scope.

The count costs three round trips. A scope above the cap rarely gets small again, so the process
remembers such a scope for ``_WIDE_TTL_SEC`` and does not count it. It never remembers a narrow
scope, because an import can make that one large at once.
"""

from __future__ import annotations

import time
from typing import Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.dense_scan import dense_exact_max_rows
from ..shared.platform.logs import logger
from .sql_filters import (
    _SEMANTIC_PROCEDURAL_TIERS,
    _own_project_sql,
    _ownership_clause,
    _ownership_clause_params,
    _project_sql_params,
    _tier_sql,
)

# A tier filter with more names than this holds most rows of an owner, so it narrows too little.
_MAX_COUNTED_TIERS = 2

_WIDE_TTL_SEC: Final = 300.0
_WIDE_MAX_SCOPES: Final = 2048
# The scopes above the cap, each with the time until which the process trusts that.
_wide_until: dict[tuple[object, ...], float] = {}


def reset_for_testing() -> None:
    _wide_until.clear()


def _scope_key(
    cap: int,
    user_id: str | list[str],
    project: str | list[str] | None,
    tier_filter: list[str] | None,
) -> tuple[object, ...]:
    return (
        cap,
        *(tuple(part) if isinstance(part, list) else part for part in (user_id, project)),
        None if tier_filter is None else tuple(tier_filter),
    )


def _remember_wide(key: tuple[object, ...]) -> None:
    if len(_wide_until) >= _WIDE_MAX_SCOPES:
        _wide_until.clear()
    _wide_until[key] = time.monotonic() + _WIDE_TTL_SEC


def _capped_count_sql(where: str) -> str:
    return (
        "(SELECT count(*) FROM (SELECT 1 FROM session_memory "
        f"WHERE {where} LIMIT :count_limit) AS scope)"
    )


def _build_scope_count_sql(
    user_id: str | list[str],
    project: str | list[str] | None,
    tier_filter: list[str] | None,
) -> str:
    """One boolean: does the scope hold fewer than ``:count_limit`` rows?

    A named project also reads the global durable rows, so they add to its own rows. A short tier
    filter can qualify the scope alone. PostgreSQL runs that second count only when it needs it.
    """
    owned = _ownership_clause(user_id)
    rows = _capped_count_sql(
        owned if project is None else f"{owned} AND {_own_project_sql(project)}"
    )
    if isinstance(project, str) or project:
        # The predicate of ix_session_memory_latest_derived_project.
        durable = _tier_sql(list(_SEMANTIC_PROCEDURAL_TIERS))
        rows += " + " + _capped_count_sql(
            f'{owned} AND project IS NULL AND "isLatest" IS TRUE{durable}'
        )
    fits = f"{rows} < :count_limit"
    if tier_filter is not None and len(tier_filter) <= _MAX_COUNTED_TIERS:
        fits += f" OR {_capped_count_sql(owned + _tier_sql(tier_filter))} < :count_limit"
    return f"SELECT {fits}"


async def prefer_exact_scan(
    session: AsyncSession,
    *,
    user_id: str | list[str],
    project: str | list[str] | None,
    tier_filter: list[str] | None,
) -> bool:
    """Whether the scope is small enough for an exact scan (PostgreSQL callers only).

    A SAVEPOINT contains the count, so a failed count does not abort the transaction of the
    search. The search then uses the vector index.
    """
    if not (cap := dense_exact_max_rows()):
        return False
    # Take the connection first. With a full pool, the count and the scan settings would each
    # swallow the pool timeout and wait again. Here it ends the search after one wait.
    await session.connection()
    key = _scope_key(cap, user_id, project, tier_filter)
    if _wide_until.get(key, 0.0) > time.monotonic():
        return False
    statement = text(_build_scope_count_sql(user_id, project, tier_filter))
    params = {
        "count_limit": cap + 1,
        **_ownership_clause_params(user_id),
        **_project_sql_params(project),
    }
    try:
        async with session.begin_nested():
            fits = bool((await session.execute(statement, params)).scalar())
    except Exception as exc:  # noqa: BLE001 — a failed count must never fail the search
        # The message of a database error holds the bound values, so only the type goes to the log.
        logger.warn(
            "[memory] dense scope count failed, the search uses the vector index: "
            f"{type(exc).__name__}"
        )
        return False
    if not fits:
        _remember_wide(key)
    return fits
