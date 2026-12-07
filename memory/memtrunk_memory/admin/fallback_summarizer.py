"""The instance fallback summarizer: the master admin's read and write.

One endpoint every entitled user's chain may end in. The key is write-only: it is sealed on save, never
returned, never logged and never present in an audit row, which carries the masked view only.
"""

from __future__ import annotations

from ..ingestion.summarizer import SUPPORTED_SUMMARIZER_PROVIDERS
from ..repositories import fallback_summarizer
from ..shared.endpoint_cipher import EndpointCipherUnavailable
from ..shared.platform.engine import get_memory_sessionmaker
from .envelope import AdminCall, AdminResult, AuditEvent, MemoryActor, MemoryAdminError
from .summarizer import STORAGE_UNAVAILABLE


async def get_fallback(actor: MemoryActor, call: AdminCall) -> AdminResult:
    async with get_memory_sessionmaker()() as session:
        return AdminResult(await fallback_summarizer.get_fallback_masked(session))


async def put_fallback(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Replace the fallback's settings. Saving a key needs MEMORY_ENDPOINT_ENCRYPTION_KEY: without it
    the save is refused with 409 and nothing is stored. Omitting the key keeps the stored one only
    while provider, baseUrl and keySource are unchanged; changing the endpoint without sending a key
    is refused with 422, so a stored key never follows a different endpoint."""
    body = call.body
    if body["provider"] not in SUPPORTED_SUMMARIZER_PROVIDERS:
        raise MemoryAdminError(422, f"unsupported provider: {body['provider']}")
    if (base_url := body["baseUrl"]) and not base_url.startswith(("http://", "https://")):
        raise MemoryAdminError(422, "baseUrl must be http(s)://")
    try:
        async with get_memory_sessionmaker()() as session, session.begin():
            before = await fallback_summarizer.get_fallback_masked(session)
            if (
                before["configured"]
                and "apiKey" not in body
                and (before["keySource"], before["provider"], before["baseUrl"])
                != (body["keySource"], body["provider"], base_url)
            ):
                raise MemoryAdminError(
                    422, "apiKey is required when keySource, provider or baseUrl changes"
                )
            after = await fallback_summarizer.put_fallback(
                session,
                provider=body["provider"],
                base_url=base_url,
                model=body["model"],
                key_source=body["keySource"],
                key_id=body["keyId"],
                enabled=body["enabled"],
                daily_cap_usd=body["dailyCapUsd"],
                updated_by=actor.user_id,
                api_key=body.get("apiKey"),
                replace_key="apiKey" in body,
            )
    except EndpointCipherUnavailable as exc:
        raise MemoryAdminError(409, STORAGE_UNAVAILABLE) from exc
    return AdminResult(
        after,
        (AuditEvent("memory.fallbackSummarizer", "setting", "fallbackSummarizer", before, after),),
    )
