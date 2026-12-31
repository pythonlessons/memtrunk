"""Capture: the inbox push and the document sync, the ways turns and docs enter memory, plus the excerpt wire types."""

from __future__ import annotations

from collections.abc import Sequence

from ..ingestion.doc_sync import sync_doc_rows as sync_docs
from ..ingestion.enrichment import announce_new_turns
from ..repositories import capture_inbox, enrichment_backlog
from ..shared.capture import (
    CAPTURE_MAX_BATCH,
    EXCERPT_MAX_CHARS,
    EXCERPT_MAX_REQUEST_CHARS,
    EXCERPT_MAX_ROWS,
    CaptureExcerpt,
    CaptureExcerptsResult,
    CaptureResult,
    CaptureTurn,
    DocSyncResult,
    DocSyncRow,
)
from ..shared.models import IMPORTED_SIDECHAIN_AGENT_ID
from ..shared.platform.engine import get_memory_sessionmaker
from ..shared.platform.logs import logger
from ..shared.runtime_config import get_settings

# A sanity ceiling, not the gateway's cap: that one is operator-raisable
# (session_content_max_bytes), so a tight limit here would silently reject legitimate turns.
_MAX_CONTENT_BYTES = 1_048_576
_MAX_KEY_CHARS = 512
_ROLES = frozenset({"user", "assistant"})


def _well_formed(turn: CaptureTurn) -> bool:
    return bool(
        turn.capture_key
        and len(turn.capture_key) <= _MAX_KEY_CHARS
        and turn.user_id
        and turn.ts
        and turn.role in _ROLES
        and isinstance(turn.content, str)
        and len(turn.content.encode("utf-8")) <= _MAX_CONTENT_BYTES
    )


async def capture_turns(turns: Sequence[CaptureTurn]) -> CaptureResult | None:
    """Push up to ``CAPTURE_MAX_BATCH`` already-redacted turns into the inbox, idempotently.

    The caller decides consent, no-persist and redaction. With auth on, this service only narrows
    that verdict: it stores no turn of a user whose memory is off. A Deep memory forbid alone does
    not count, and a user with no mirror row is not off. It reads this state once and takes no
    consent lock, so a switch that goes off after the read does not stop the write.

    Malformed turns, turns of an off user and an oversized batch are counted as ``rejected`` and
    never retried. None means that the state read or the write failed. The caller may then retry
    the same turns, which is safe because a turn already held is skipped. Never raises, except
    for task cancellation.

    A ``rt:`` turn whose twin the hook path already stored counts as a duplicate and is not
    stored (see ``capture_inbox.drop_cross_path_twins``).
    """
    if len(turns) > CAPTURE_MAX_BATCH:
        return CaptureResult(0, 0, len(turns))
    valid = [turn for turn in turns if _well_formed(turn)]
    if not valid:
        return CaptureResult(0, 0, len(turns))
    try:
        async with get_memory_sessionmaker()() as session, session.begin():
            if get_settings().auth_enabled:
                users = {turn.user_id for turn in valid}
                off = await enrichment_backlog.off_user_ids(session, users)
                valid = [turn for turn in valid if turn.user_id not in off]
            kept = await capture_inbox.drop_cross_path_twins(session, valid, live=True)
            inserted = await capture_inbox.insert_turns(session, kept)
    except Exception as exc:  # noqa: BLE001 - fail-open: capture must never break the caller
        logger.warn(f"[Capture] inbox push failed: {type(exc).__name__}", exc_info=True)
        return None
    if inserted:
        await announce_new_turns()
    return CaptureResult(inserted, len(valid) - inserted, len(turns) - len(valid))


__all__: list[str] = [
    "CAPTURE_MAX_BATCH",
    "EXCERPT_MAX_CHARS",
    "EXCERPT_MAX_REQUEST_CHARS",
    "EXCERPT_MAX_ROWS",
    "IMPORTED_SIDECHAIN_AGENT_ID",
    "CaptureExcerpt",
    "CaptureExcerptsResult",
    "CaptureResult",
    "CaptureTurn",
    "DocSyncResult",
    "DocSyncRow",
    "capture_turns",
    "sync_docs",
]
