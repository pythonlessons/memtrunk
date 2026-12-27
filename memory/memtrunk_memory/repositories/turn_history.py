"""The rows of a session that place its turns, as columns that ``unread_turns.placed_turns`` reads
in place of ``session_memory``: the stored rows, the archive rows and the captured turns with no
memory row. A digest and an erase read one history, so they give one turn one place. Nothing here
returns the text of a turn.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from sqlalchemy import BigInteger, Subquery, literal, null, select, true, union_all

from ..shared.models import MemoryCaptureTurn, SessionMemory, SessionMemoryArchive
from .enrichment_backlog import _ARCHIVED_TURN

# The history gives one id to each row: a memory id as it is, a captured turn id as a negative
# number and an archive id above this one.
ARCHIVE_IDS: Final = 2**40

# A captured turn that places by itself. Else its memory row or its archive row places.
UNSTORED = (
    ~select(SessionMemory.id).where(SessionMemory.sessionContentId == MemoryCaptureTurn.id).exists()
    & ~_ARCHIVED_TURN
)


def turn_history(user_id: str, session_ids: Sequence[str], *, waiting: bool) -> Subquery:
    """The rows of the sessions that place a turn or wait. At one time a captured turn comes after
    each row, because its own row gets a higher id.

    With *waiting*, as an erase reads it, each ``working`` row reads as unread, also after a digest
    read it. Else, as a digest reads it, only a stored row can be unread, and it keeps its
    ``tier``, ``consolidatedAt`` and length. The other rows only place, so no digest counts them."""
    read_at = null() if waiting else SessionMemory.consolidatedAt
    text = literal("") if waiting else SessionMemory.content
    archive_tier = SessionMemoryArchive.tier if waiting else literal("")
    captured_tier = literal("working" if waiting else "")
    legs = [
        select(
            number.label("id"),
            seq.label("seq"),
            literal(inbox).label("inbox"),
            model.userId,
            model.sessionId,
            model.ts,
            model.project,
            model.placedProject,
            model.role,
            model.sessionKind,
            tier.label("tier"),
            consolidated.label("consolidatedAt"),
            content.label("content"),
        ).where(model.userId == user_id, model.sessionId.in_(session_ids), extra)
        for model, number, seq, inbox, tier, consolidated, content, extra in (
            (
                SessionMemory,
                SessionMemory.id,
                SessionMemory.id,
                0,
                SessionMemory.tier,
                read_at,
                text,
                true(),
            ),
            (
                SessionMemoryArchive,
                literal(ARCHIVE_IDS, BigInteger) + SessionMemoryArchive.id,
                SessionMemoryArchive.memoryId,
                0,
                archive_tier,
                null(),
                literal(""),
                true(),
            ),
            (
                MemoryCaptureTurn,
                -MemoryCaptureTurn.id,
                MemoryCaptureTurn.id,
                1,
                captured_tier,
                null(),
                literal(""),
                UNSTORED,
            ),
        )
    ]
    return union_all(*legs).subquery()
