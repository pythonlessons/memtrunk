"""The admin export of the inactive-memory archive, as a bounded NDJSON stream.

Master admin only (the registry policy also refuses an impersonating actor), and off until ``memoryArchiveExportEnabled`` is True. The stream is one JSON
object per line. Each row line carries the archive metadata and a ``contentState``. The text
travels only when the owner's session-content consent holds now. A last ``_meta`` line closes the
stream with the row and byte counts and whether the export reached the end of the data.

The audit row has two halves. The operation returns the start row before the first byte, in
``AdminStream.audit``. A stream cannot return a row after its last byte, so the closing counts
travel in the ``_meta`` line, and a relay that never saw that line knows the stream was cut short.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import anyio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import session_memory_archive
from ..shared.models import SessionMemoryArchive
from ..shared.platform.engine import get_memory_sessionmaker
from ..shared.platform.logs import logger
from ..shared.runtime_config import archive_export_enabled
from ..shared.zstd_codec import ZstdCodecError, decompress_text
from .envelope import AdminCall, AdminStream, AuditEvent, MemoryActor, MemoryAdminError

FORMAT_VERSION = 1
MAX_BYTES = 256 * 1024 * 1024
MAX_SECONDS = 120.0
_FLIGHT_GRACE_SECONDS = 30.0

_flight_started: float | None = None

# str.splitlines() also breaks a line at these three code points. json.dumps leaves them raw
# with ensure_ascii=False, so a consumer that splits on them would cut one row into pieces.
_LINE_BREAKERS = {0x85: "\\u0085", 0x2028: "\\u2028", 0x2029: "\\u2029"}


def _admit() -> None:
    """Allow one export at a time. A flight older than its own limit counts as gone, so a stream
    whose release never ran cannot block the next export for ever."""
    global _flight_started
    now = time.monotonic()
    if _flight_started is not None and now - _flight_started < MAX_SECONDS + _FLIGHT_GRACE_SECONDS:
        raise MemoryAdminError(
            429, "An archive export is already running", {"Retry-After": str(int(MAX_SECONDS))}
        )
    _flight_started = now


def _release(token: float) -> None:
    global _flight_started
    if _flight_started == token:
        _flight_started = None


def _row_line(row: SessionMemoryArchive, state: str, content: str | None) -> bytes:
    payload = {
        "id": row.id,
        "memoryId": row.memoryId,
        "sessionContentId": row.sessionContentId,
        "userId": row.userId,
        "sessionId": row.sessionId,
        "project": row.project,
        "ts": row.ts,
        "role": row.role,
        "tier": row.tier,
        "importance": row.importance,
        "originClass": row.originClass,
        "sessionKind": row.sessionKind,
        "accessCount": row.accessCount,
        "lastAccessedAt": row.lastAccessedAt,
        "archivedAt": row.archivedAt,
        "contentState": state,
        "content": content,
    }
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).translate(_LINE_BREAKERS)
    return line.encode() + b"\n"


def _line(row: SessionMemoryArchive, consents: bool) -> bytes:
    if row.contentZ is None or row.codec is None or row.rawBytes is None:
        return _row_line(row, "not_stored", None)
    if not consents:
        return _row_line(row, "consent_withdrawn", None)
    try:
        text = decompress_text(row.contentZ, row.codec, row.rawBytes)
    except ZstdCodecError:
        return _row_line(row, "unreadable", None)
    return _row_line(row, "text", text)


def _meta_line(rows: int, size: int, *, complete: bool, reason: str | None) -> bytes:
    meta = {
        "formatVersion": FORMAT_VERSION,
        "rows": rows,
        "bytes": size,
        "complete": complete,
        "reason": reason,
    }
    return json.dumps({"_meta": meta}, separators=(",", ":")).encode() + b"\n"


async def _fetch(
    sm: async_sessionmaker[AsyncSession], after_id: int, limit: int, filters: dict[str, str | None]
) -> tuple[list[SessionMemoryArchive], set[str]]:
    # A client that leaves cancels the export. A cancel inside the session block can leave the
    # connection checked out, so the leave waits until the block ends.
    with anyio.CancelScope(shield=True):
        async with sm() as session:
            page = await session_memory_archive.page(
                session, after_id=after_id, limit=limit, **filters
            )
            consenting = await session_memory_archive.consenting_owners(
                session, {row.userId for row in page}
            )
    return page, consenting


async def _stream(body: dict[str, Any], token: float) -> AsyncIterator[bytes]:
    sm = get_memory_sessionmaker()
    filters = {
        "user_id": body["userId"],
        "project": body["project"],
        "archived_since": body["archivedSince"],
        "archived_until": body["archivedUntil"],
    }
    started = time.monotonic()
    rows = size = after_id = 0
    reason: str | None = None
    try:
        while True:
            if time.monotonic() - started >= MAX_SECONDS:
                reason = "time_limit"
                break
            want = min(body["pageSize"], body["maxRows"] - rows)
            page, consenting = await _fetch(sm, after_id, max(want, 1), filters)
            if not page:
                break
            if want == 0:
                reason = "row_limit"
                break
            for row in page:
                line = await asyncio.to_thread(_line, row, row.userId in consenting)
                if size + len(line) > MAX_BYTES:
                    reason = "byte_limit"
                    break
                size += len(line)
                rows += 1
                yield line
            if reason or len(page) < want:
                break
            after_id = page[-1].id
    except Exception as exc:  # noqa: BLE001 - the stream is already open, so it closes with a reason
        logger.error(f"[ArchiveExport] stream failed: {type(exc).__name__}")
        reason = "error"
    finally:
        _release(token)
    yield _meta_line(rows, size, complete=reason is None, reason=reason)


async def export_archive(actor: MemoryActor, call: AdminCall) -> AdminStream:
    if not archive_export_enabled():
        raise MemoryAdminError(403, "Archive export is switched off")
    body = dict(call.body)
    _admit()
    token = _flight_started
    assert token is not None
    scope = {key: body[key] for key in ("userId", "project", "archivedSince", "archivedUntil")}
    return AdminStream(
        _stream(body, token),
        "application/x-ndjson",
        {"Cache-Control": "private, no-store", "X-Accel-Buffering": "no"},
        (
            AuditEvent(
                "memory.archive_export",
                "user" if body["userId"] else "archive",
                body["userId"],
                after={"phase": "start", "formatVersion": FORMAT_VERSION, "scope": scope}
                | {"pageSize": body["pageSize"], "maxRows": body["maxRows"]},
            ),
        ),
        lambda: _release(token),
    )
