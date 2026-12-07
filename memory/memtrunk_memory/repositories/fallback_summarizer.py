"""Repository for the one instance fallback summarizer row and the per-user entitlement to it.

``get_fallback_masked`` is the API-facing read and never carries the key. ``get_fallback_raw`` is
internal to the summarizer resolver: it opens the sealed key. ``put_fallback`` is the only writer;
its key argument is write-only (kept, cleared or sealed) and a key is never stored in clear. Who may
use the fallback is the mirrored principal's ``summarizerFallbackAllowed`` flag: ``user_entitled``
reads it, closed for an unknown, disabled or unflagged user and open while auth is off.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.endpoint_cipher import EndpointCipherError, require_endpoint_cipher
from ..shared.models import MemoryFallbackSummarizer, MemoryPrincipal
from ..shared.platform import clock
from ..shared.platform.logs import logger
from ..shared.runtime_config import get_settings

ROW_ID = 1
DEFAULT_DAILY_CAP_USD = 1.0
MAX_DAILY_CAP_USD = 1_000_000.0


def _masked(row: MemoryFallbackSummarizer | None) -> dict[str, Any]:
    if row is None:
        return {
            "configured": False,
            "provider": None,
            "baseUrl": None,
            "model": None,
            "keySource": None,
            "keyId": None,
            "apiKeyConfigured": False,
            "enabled": False,
            "dailyCapUsd": DEFAULT_DAILY_CAP_USD,
            "updatedAt": None,
            "updatedBy": None,
        }
    return {
        "configured": True,
        "provider": row.provider,
        "baseUrl": row.baseUrl,
        "model": row.model,
        "keySource": row.keySource,
        "keyId": row.keyId,
        "apiKeyConfigured": bool(row.apiKeyCiphertext),
        "enabled": row.enabled,
        "dailyCapUsd": row.dailyCapUsd,
        "updatedAt": row.updatedAt,
        "updatedBy": row.updatedBy,
    }


def _open_key(row: MemoryFallbackSummarizer) -> str | None:
    """The key in clear, or None when there is none or the sealed copy cannot be opened (secret
    unset, rotated or malformed): an unreadable key reads as no key, so the fallback is skipped."""
    if not row.apiKeyCiphertext:
        return None
    try:
        return require_endpoint_cipher().decrypt(row.apiKeyCiphertext)
    except EndpointCipherError:
        logger.warn(
            "[MemorySummarizer] the fallback endpoint key cannot be opened; fallback skipped"
        )
        return None


async def _row(session: AsyncSession) -> MemoryFallbackSummarizer | None:
    return await session.get(MemoryFallbackSummarizer, ROW_ID, populate_existing=True)


async def get_fallback_masked(session: AsyncSession) -> dict[str, Any]:
    """The fallback as the admin API shows it: ``apiKeyConfigured`` only, never the key."""
    return _masked(await _row(session))


async def get_fallback_raw(session: AsyncSession) -> dict[str, Any] | None:
    """The stored fallback with its key opened, or None when none was ever saved.

    Internal use only (the summarizer resolver): never expose this dict through an API response."""
    if (row := await _row(session)) is None:
        return None
    return {
        "provider": row.provider,
        "baseUrl": row.baseUrl,
        "model": row.model,
        "keySource": row.keySource,
        "keyId": row.keyId,
        "ownerUserId": row.ownerUserId,
        "apiKey": _open_key(row),
        "enabled": row.enabled,
        "dailyCapUsd": row.dailyCapUsd,
    }


async def put_fallback(
    session: AsyncSession,
    *,
    provider: str,
    base_url: str | None,
    model: str,
    key_source: str,
    key_id: str | None,
    enabled: bool,
    daily_cap_usd: float,
    updated_by: str,
    api_key: str | None,
    replace_key: bool,
) -> dict[str, Any]:
    """Replace the fallback's settings and return the masked result.

    The key is write-only. With ``replace_key`` False the stored key is kept, but only while
    *key_source* is unchanged: a key never moves to another source. With ``replace_key`` True a
    non-empty *api_key* is sealed and an empty or None one clears it. Sealing needs
    MEMORY_ENDPOINT_ENCRYPTION_KEY: without it ``EndpointCipherUnavailable`` is raised before
    anything is written, so no key is ever stored in clear. A "provider-key" row records who sealed
    it as ``ownerUserId``, the identity the resolver re-checks at every use.
    """
    prior = await _row(session)
    kept = (
        prior if prior is not None and not replace_key and prior.keySource == key_source else None
    )
    ciphertext: str | None = None
    owner: str | None = None
    if replace_key and api_key:
        ciphertext, owner = require_endpoint_cipher().encrypt(api_key), updated_by
    elif kept is not None:
        ciphertext, owner = kept.apiKeyCiphertext, kept.ownerUserId
    values = {
        "provider": provider,
        "baseUrl": base_url,
        "model": model,
        "keySource": key_source,
        "keyId": key_id,
        "ownerUserId": owner if key_source == "provider-key" else None,
        "apiKeyCiphertext": ciphertext,
        "enabled": enabled,
        "dailyCapUsd": daily_cap_usd,
        "updatedAt": clock.now_iso(),
        "updatedBy": updated_by,
    }
    insert = sqlite_insert if session.get_bind().dialect.name == "sqlite" else postgresql_insert
    await session.execute(
        insert(MemoryFallbackSummarizer)
        .values(id=ROW_ID, **values)
        .on_conflict_do_update(index_elements=[MemoryFallbackSummarizer.id], set_=values)
    )
    return _masked(await _row(session))


async def user_entitled(session: AsyncSession, user_id: str) -> bool:
    """Whether *user_id* may be served from the instance fallback: an enabled mirrored principal
    carrying ``summarizerFallbackAllowed`` (an unknown user is denied), or anyone while auth is off."""
    if not get_settings().auth_enabled:
        return True
    return (
        await session.scalar(
            select(MemoryPrincipal.userId).where(
                MemoryPrincipal.userId == user_id,
                MemoryPrincipal.enabled.is_(True),
                MemoryPrincipal.summarizerFallbackAllowed.is_(True),
            )
        )
        is not None
    )


async def owner_permitted(session: AsyncSession, owner_user_id: str | None) -> bool:
    """A shared provider key's copy keeps serving only while its owner is still an enabled master
    admin on the mirror (any owner while auth is off)."""
    if not get_settings().auth_enabled:
        return True
    if owner_user_id is None:
        return False
    return (
        await session.scalar(
            select(MemoryPrincipal.userId).where(
                MemoryPrincipal.userId == owner_user_id,
                MemoryPrincipal.enabled.is_(True),
                MemoryPrincipal.role == "master_admin",
            )
        )
        is not None
    )


async def row_serves(session: AsyncSession, row: dict[str, Any]) -> bool:
    """Whether a stored fallback can serve at all: enabled, a readable key, a daily cap above zero
    (0 turns it off for everyone), and for a "provider-key" source an owner who is still an enabled
    master admin."""
    return bool(
        row["enabled"]
        and row["apiKey"]
        and row["dailyCapUsd"] > 0
        and (
            row["keySource"] != "provider-key" or await owner_permitted(session, row["ownerUserId"])
        )
    )


async def serving_fallback(session: AsyncSession, user_id: str) -> dict[str, Any] | None:
    """The saved fallback (key opened: internal use only) when it can serve *user_id*, whatever
    their spend, else None. The one predicate behind the console's availability and inject
    readiness: a saved row only, never the environment seed. Most instances never save a row, so
    it is read first."""
    if (row := await get_fallback_raw(session)) is None:
        return None
    return row if await user_entitled(session, user_id) and await row_serves(session, row) else None
