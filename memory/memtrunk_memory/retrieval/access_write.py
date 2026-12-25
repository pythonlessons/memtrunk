"""The write of ``accessCount`` and ``lastAccessedAt`` after a recall.

Each recall writes both fields, unless the daily mode is in effect. Then a row is written at most
once for each UTC day. The process remembers the rows that have the stamp of the day, so a recall
that shows only such rows opens no database connection.

A SQLite file with no table rebuild yet (shared/platform/sqlite_ids.py) can give the id of a
deleted row to a new row. The new row can then miss its stamp until the next day. The stamp is advisory, so this is acceptable. The remembered ids belong to the one memory
database of the process. A process that changes the database on the same day can miss stamps too.
"""

from __future__ import annotations

from typing import Final

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import session_memory
from ..repositories.access_stamp import ids_stamped_since, stamp_ids_older_than
from ..shared.access_mode import daily_access_write_in_effect, day_start_iso

_MAX_KNOWN_IDS: Final = 50_000

# The rows that this process knows as stamped on the UTC day ``_day``.
_day = ""
_known: set[int] = set()


def reset_for_testing() -> None:
    global _day
    _day = ""
    _known.clear()


def _unknown_ids(memory_ids: list[int], day: str) -> list[int]:
    global _day
    if day != _day:
        _known.clear()
        _day = day
    return sorted(set(memory_ids) - _known)


def _remember(ids: set[int], day: str) -> None:
    # A write of another day can run while this one waits. Its set must not get ids of this day.
    if day != _day:
        return
    if len(_known) >= _MAX_KNOWN_IDS:
        _known.clear()
    _known.update(ids)


async def write_access(
    sm: async_sessionmaker[AsyncSession], *, memory_ids: list[int], stamp_iso: str
) -> None:
    """Write the access fields of the recalled rows. Errors are the caller's to swallow."""
    if not daily_access_write_in_effect():
        await session_memory.record_access(sm, memory_ids=memory_ids, stamp_iso=stamp_iso)
        return
    day = stamp_iso[:10]
    if not (ids := _unknown_ids(memory_ids, day)):
        return
    since = day_start_iso(stamp_iso)
    async with sm() as session:
        stamped = await ids_stamped_since(session, ids, since_iso=since)
        if rest := [memory_id for memory_id in ids if memory_id not in stamped]:
            stamped |= await stamp_ids_older_than(
                session, rest, since_iso=since, stamp_iso=stamp_iso
            )
            await session.commit()
    _remember(stamped, day)
