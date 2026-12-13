"""Purge the hidden rows of the subagent turn-facts stage, with a dry run and an approval hash.

A shadow or holdout run writes hidden rows that no reader shows. This command is the rollback for
them. It deletes the hidden rows of every report that has a hidden-arm run row and no ``on`` run
row, then the run rows of those reports. The run rows go last, so an interrupted purge still finds
its reports and finishes on the next run. The output holds user ids and counts, never row text.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from itertools import batched
from typing import Final

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import session_memory, subagent_turn_fact_run

PLAN_VERSION: Final = 1
_PAGE_IDS: Final = 20_000
_DELETE_BATCH: Final = 500
_BATCH_PAUSE_S: Final = 0.05


class PurgeError(Exception):
    """The purge refuses to run. The message holds no row text."""


@dataclass(slots=True)
class _UserPurge:
    user_id: str
    report_ids: set[int]
    hidden_rows: int = 0
    ledger_rows: int = 0


async def _hidden_row_pages(
    sm: async_sessionmaker[AsyncSession], user_id: str, report_ids: set[int]
) -> AsyncIterator[list[int]]:
    """The ids of the hidden rows of *report_ids*, one list for each window of ``_PAGE_IDS`` ids.

    The count and the delete both read through this function. SQL applies the marker. This
    function checks ``sourceIds[0]``, which the stage writes as the report id. A hidden row has a
    higher id than its report, so the scan starts at the lowest report id.
    """
    if not report_ids:
        return
    after = min(report_ids) - 1
    async with sm() as session:
        top = await session_memory.max_memory_id(session)
    while after < top:
        upto = min(after + _PAGE_IDS, top)
        async with sm() as session:
            rows = await session_memory.subagent_hidden_rows(
                session, user_id=user_id, after_id=after, upto_id=upto
            )
        if ids := [
            row_id
            for row_id, source_ids in rows
            if isinstance(source_ids, list)
            and source_ids
            and _is_planned(source_ids[0], report_ids)
        ]:
            yield ids
        after = upto


def _is_planned(source_id: object, report_ids: set[int]) -> bool:
    return isinstance(source_id, int) and source_id in report_ids


def _plan_hash(users: list[str] | None, entries: Sequence[_UserPurge]) -> str:
    body = {
        "version": PLAN_VERSION,
        "filters": {"users": users},
        "users": [
            {"userId": e.user_id, "hiddenRows": e.hidden_rows, "ledgerRows": e.ledger_rows}
            for e in entries
        ],
    }
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


async def make_plan(
    sm: async_sessionmaker[AsyncSession], users: Sequence[str] | None = None
) -> tuple[list[_UserPurge], str]:
    """Count the hidden rows and the run rows of each user. Writes nothing."""
    chosen = sorted(set(users)) if users else None
    async with sm() as session:
        scope = chosen or await subagent_turn_fact_run.hidden_run_user_ids(session)
    entries: list[_UserPurge] = []
    for user_id in scope:
        async with sm() as session:
            report_ids = await subagent_turn_fact_run.hidden_report_ids(session, user_id)
            ledger_rows = await subagent_turn_fact_run.count_hidden_runs(
                session, user_id, sorted(report_ids)
            )
        hidden_rows = sum([len(ids) async for ids in _hidden_row_pages(sm, user_id, report_ids)])
        entries.append(_UserPurge(user_id, report_ids, hidden_rows, ledger_rows))
    return entries, _plan_hash(chosen, entries)


def render_plan(entries: Sequence[_UserPurge], plan_hash: str) -> str:
    lines = [f"{'user':<60} {'hidden_rows':>12} {'ledger_rows':>12}"]
    lines += [f"{e.user_id:<60} {e.hidden_rows:>12} {e.ledger_rows:>12}" for e in entries]
    lines += [
        "",
        f"hidden_rows={sum(e.hidden_rows for e in entries)} "
        f"ledger_rows={sum(e.ledger_rows for e in entries)}",
        f"purge_hash={plan_hash}",
    ]
    return "\n".join(lines)


async def _purge_user(sm: async_sessionmaker[AsyncSession], entry: _UserPurge) -> tuple[int, int]:
    """Delete the hidden rows in batches, then the run rows. Each batch commits on its own."""
    rows = ledger = 0
    async for page in _hidden_row_pages(sm, entry.user_id, entry.report_ids):
        for batch in batched(page, _DELETE_BATCH):
            async with sm() as session, session.begin():
                rows += await session_memory.delete_subagent_hidden_rows(
                    session, user_id=entry.user_id, ids=batch
                )
            await asyncio.sleep(_BATCH_PAUSE_S)
    for batch in batched(sorted(entry.report_ids), _DELETE_BATCH):
        async with sm() as session, session.begin():
            ledger += await subagent_turn_fact_run.delete_hidden_runs(session, entry.user_id, batch)
        await asyncio.sleep(_BATCH_PAUSE_S)
    return rows, ledger


async def run_purge(
    sm: async_sessionmaker[AsyncSession], *, users: Sequence[str] | None, approve: str | None
) -> None:
    """Print the plan. With *approve* equal to the plan hash, apply it and print the totals."""
    entries, plan_hash = await make_plan(sm, users)
    print(render_plan(entries, plan_hash))
    if approve is None:
        print("dry run only: add --approve HASH to purge")
        return
    if approve != plan_hash:
        raise PurgeError("approved hash does not equal the live plan hash, run the dry run again")
    purged = [await _purge_user(sm, entry) for entry in entries]
    print(f"purged hidden_rows={sum(r for r, _ in purged)} ledger_rows={sum(g for _, g in purged)}")
