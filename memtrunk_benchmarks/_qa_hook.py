"""The hook-shaped ingest of ``qa_bench``: the corpus of a hook-only install.

A real hook-only install runs ``memory_capture_turn`` and the in-process enrichment, and it never
calls ``memory_remember``. ``--ingest hook`` builds that corpus and then reads it back, so the
runner knows which dataset turn each stored memory holds. The map is bookkeeping for the gold
rows. The reader never sees it.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from memtrunk_memory.hooks_cli import (
    SessionMemory,
    drain_local_enrichment,
    effective_min_content_chars,
    get_memory_sessionmaker,
    select,
    unenriched_turns,
)

from . import _common, _qa_llm

_KEY_LIMIT: Final = 128
_CAPTURE_TABLE: Final = "memory_capture_turn"


class HookIngestError(_qa_llm.QaLlmError):
    """The stored corpus is not the corpus of the dataset. The message is safe to print."""


@dataclass(frozen=True, slots=True)
class HookCorpus:
    ref_by_id: dict[int, str]
    captured: int
    enriched: int
    unstored: tuple[str, ...]


def capture_key(session_id: str, index: int) -> str:
    """The dedup key that the memory package gives the capture row of one runner turn."""
    key = f"ingest:{session_id}:{session_id}:{index}"
    return f"imp:{key if len(key) <= _KEY_LIMIT else uuid.uuid5(uuid.NAMESPACE_OID, key)}"


def hook_line(memory: Mapping[str, Any]) -> str:
    """The line that the product renders for a recalled row: ``[ts] role: text`` on one line."""
    return f"[{memory['ts']}] {memory['role']}: {' '.join(str(memory['content']).split())}"


async def settle(case: _common.Case) -> HookCorpus:
    """Enrich every captured turn of *case*, then read the stored corpus back."""
    await drain_local_enrichment()
    if left := await unenriched_turns(case.user_id):
        raise HookIngestError(
            f"{case.user_id}: {left} captured turns are still not enriched, so the corpus would "
            "not be the corpus of the dataset"
        )
    return await stored_corpus(case.user_id, case)


async def stored_corpus(store_user: str, case: _common.Case) -> HookCorpus:
    """Join each stored memory to its capture row and to its dataset turn, and check both.

    A capture row that no dataset turn explains, a dataset turn that has no capture row, a stored
    memory that no capture row made, and a memory whose role, session or text differs from its
    turn each stop the run. A turn under the enrichment floor has a capture row and no memory.
    """
    capture = SessionMemory.metadata.tables[_CAPTURE_TABLE]
    turns = {
        capture_key(session.id, index): (session, turn)
        for session in case.sessions
        for index, turn in enumerate(session.turns)
    }
    async with get_memory_sessionmaker()() as db:
        keys = set(
            (await db.execute(select(capture.c.captureKey).where(capture.c.userId == store_user)))
            .scalars()
            .all()
        )
        rows = (
            await db.execute(
                select(
                    SessionMemory.id,
                    SessionMemory.role,
                    SessionMemory.content,
                    SessionMemory.sessionId,
                    capture.c.captureKey,
                )
                .join(
                    capture,
                    capture.c.id == SessionMemory.sessionContentId,
                    isouter=True,
                )
                .where(SessionMemory.userId == store_user)
                .order_by(SessionMemory.id)
            )
        ).all()
    if unknown := sorted(keys - turns.keys()):
        raise HookIngestError(f"{case.user_id}: the capture row {unknown[0]!r} is not a turn")
    if missing := sorted(turns.keys() - keys):
        raise HookIngestError(
            f"{case.user_id}: the turn {turns[missing[0]][1].ref} has no capture row"
        )
    ref_by_id: dict[int, str] = {}
    for memory_id, role, content, session_id, key in rows:
        if key not in turns:
            raise HookIngestError(
                f"{case.user_id}: the memory {memory_id} has no capture row, so the corpus is "
                "not a hook-only corpus"
            )
        session, turn = turns[key]
        if content != turn.text.strip():
            raise HookIngestError(
                f"{case.user_id}: the memory {memory_id} does not hold the text of the turn "
                f"{turn.ref}"
            )
        if (role, session_id) != (turn.role, session.id):
            raise HookIngestError(
                f"{case.user_id}: the memory {memory_id} has the role {role!r} in the session "
                f"{session_id!r}, and the turn {turn.ref} has {turn.role!r} in {session.id!r}"
            )
        ref_by_id[memory_id] = turn.ref
    stored = {key for *_, key in rows}
    floor = effective_min_content_chars()
    unstored = []
    for key, (_session, turn) in turns.items():
        if key in stored:
            continue
        if len(turn.text.strip()) >= floor:
            raise HookIngestError(
                f"{case.user_id}: the turn {turn.ref} is long enough to be stored and has no memory"
            )
        unstored.append(turn.ref)
    return HookCorpus(ref_by_id, len(keys), len(rows), tuple(unstored))
