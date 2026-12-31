"""The shapes that cross memory's capture boundary: turns pushed into the inbox, doc rows synced.

Pure data, stdlib only, so the in-process call and a later HTTP body carry the same fields.
Consent and no-persist are decided by the caller before it builds any of these, and redaction has
already happened. Memory does not read the meaning of an item. With auth on, ``capture_turns`` also
refuses a turn of a user whose memory is off.
"""

from __future__ import annotations

from dataclasses import dataclass, field

CAPTURE_MAX_BATCH = 100
EXCERPT_MAX_CHARS = 600
EXCERPT_MAX_ROWS = 8
EXCERPT_MAX_REQUEST_CHARS = 3600


@dataclass(frozen=True, slots=True, kw_only=True)
class CaptureTurn:
    """One already-redacted conversation turn, keyed so a repeated push is a no-op.

    ``capture_key`` is unique per user: two pushes of the same key are the same turn, whatever
    else differs. ``retention_exempt`` keeps the turn past the capture-retention window.
    """

    capture_key: str
    ts: str
    user_id: str
    role: str
    content: str
    project: str | None = None
    session_id: str | None = None
    agent_id: str | None = None
    tool_uses: str | None = None
    session_kind: str | None = None
    origin_class: str | None = None
    correlation_id: str | None = None
    retention_exempt: bool = False


@dataclass(frozen=True, slots=True)
class CaptureResult:
    """What one push did: ``accepted`` new turns, ``duplicates`` already held, ``rejected`` turns
    that are malformed, in an oversized batch or of a user whose memory is off."""

    accepted: int
    duplicates: int
    rejected: int


@dataclass(frozen=True, slots=True, kw_only=True)
class DocSyncRow:
    """One harvested document event for ``(user_id, project, doc_path)``.

    ``kind`` is ``"content"`` (replace the document's chunks when ``doc_hash`` changed) or
    ``"invalidate"`` (the document is gone; ``content`` and ``doc_hash`` are None).
    """

    user_id: str
    project: str | None
    doc_path: str
    kind: str
    content: str | None
    doc_hash: str | None
    source_session: str | None
    ts: str


@dataclass(frozen=True, slots=True)
class DocSyncResult:
    """Per-row outcome of one sync: ``applied`` replaced or removed, ``unchanged`` skipped, ``failed`` poison."""

    applied: int
    unchanged: int
    failed: int


@dataclass(frozen=True, slots=True, kw_only=True)
class CaptureExcerpt:
    """One scrubbed, capped tool-result excerpt from a judge-consented user's request.

    The gateway scrubs and caps before sending; memory re-checks both and the consent itself, so
    these fields are a claim, never a grant. ``project`` / ``session_id`` are the values the same
    request's capture turns carry, because erasure finds the rows by them.
    """

    user_id: str
    ts: str
    tool: str
    excerpt: str
    project: str | None = None
    session_id: str | None = None
    agent_id: str | None = None
    parent_agent_id: str | None = None
    correlation_id: str | None = None
    is_error: bool = False
    omitted_chars: int = 0


@dataclass(frozen=True, slots=True)
class CaptureExcerptsResult:
    """What one excerpt push did: ``accepted`` rows stored, ``dropped`` counts by reason."""

    accepted: int
    dropped: dict[str, int] = field(default_factory=dict)
