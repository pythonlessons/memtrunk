"""Seed helpers for tests that feed memory through its capture inbox.

The fields keep the shape of a ``session_content`` row, so a test written against the gateway
table moves to the inbox by changing the constructor and nothing else. Columns the inbox does not
carry (``parentAgentId``, ``model``, the token counts, ``truncated``) are accepted and dropped, and
``sourceTurnUuid`` becomes the explicit ``retentionExempt`` flag. Every turn gets a unique
``captureKey``, so seeding two identical turns seeds two rows, as it did against ``session_content``.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.shared.models import MemoryCaptureTurn

_GATEWAY_ONLY = ("parentAgentId", "model", "inputTokens", "outputTokens", "truncated")


def capture_turn(**fields: Any) -> MemoryCaptureTurn:
    for name in _GATEWAY_ONLY:
        fields.pop(name, None)
    if "sourceTurnUuid" in fields:
        fields["retentionExempt"] = fields.pop("sourceTurnUuid") is not None
    fields.setdefault("captureKey", f"t:{uuid4().hex}")
    return MemoryCaptureTurn(**fields)


async def insert_capture_turns(session: AsyncSession, rows: list[dict[str, Any]]) -> None:
    session.add_all([capture_turn(**row) for row in rows])
