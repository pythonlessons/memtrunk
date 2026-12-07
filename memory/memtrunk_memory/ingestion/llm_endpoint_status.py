"""What an operator needs to know about memory's LLM endpoints, and the startup step that seals them.

Three conditions are surfaced, on ``/healthz``, the MCP ``memory_status`` tool and the console
overview: no LLM endpoint is configured, so digests are the degraded extractive
fallback; user endpoint keys are still stored as plaintext because no
``MEMORY_ENDPOINT_ENCRYPTION_KEY`` is set; and chain rows that name a gateway-held key have not
been materialised, so memory skips them. None of them stops the service: ``/healthz`` keeps
``status: "ok"``.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import fallback_summarizer, summarizer_config
from ..shared.endpoint_cipher import endpoint_cipher
from ..shared.platform.logs import logger
from .summarizer import llm_endpoint_configured

NO_ENDPOINT_WARNING = (
    "No LLM endpoint is configured: digests use the extractive fallback, which writes summaries "
    "and decisions only (no facts or procedures). Set MEMORY_SUMMARIZER_API_KEY or add an "
    "endpoint in the summarizer settings."
)
LOCAL_NO_SUMMARIZER_WARNING = (
    "Consolidation is off: no LLM summarizer is configured, so memory keeps raw turns and writes "
    "no digest. Set MEMORY_SUMMARIZER_API_KEY in the environment of the client."
)
STATUS_UNAVAILABLE_WARNING = "Endpoint key storage status could not be read."


def plaintext_rows_warning(rows: int) -> str:
    return (
        f"{rows} user endpoint key(s) are stored as plaintext. Set MEMORY_ENDPOINT_ENCRYPTION_KEY "
        "and restart: they are sealed at startup."
    )


def unmaterialised_rows_warning(rows: int) -> str:
    return (
        f"{rows} summarizer chain row(s) name a proxy or provider key that has not been resolved "
        "and are skipped. Set MEMORY_ENDPOINT_ENCRYPTION_KEY and restart, or re-select the key."
    )


@dataclass(frozen=True, slots=True)
class LLMEndpointStatus:
    configured: bool
    warnings: tuple[str, ...]


async def llm_endpoint_status(sm: async_sessionmaker[AsyncSession]) -> LLMEndpointStatus:
    """The instance's endpoint state: whether the instance holds an LLM endpoint (the environment's
    default or an enabled saved fallback), plus a warning per condition above. A failed row read
    adds a warning instead of failing the caller."""
    configured = llm_endpoint_configured()
    try:
        async with sm() as session:
            if not configured and (row := await fallback_summarizer.get_fallback_raw(session)):
                configured = await fallback_summarizer.row_serves(session, row)
            plaintext = await summarizer_config.count_plaintext_rows(session)
            unmaterialised = await summarizer_config.count_unmaterialised_rows(session)
    except Exception as exc:  # noqa: BLE001 — a status read must never fail its caller
        logger.warn(f"[MemorySummarizer] endpoint status read failed: {type(exc).__name__}")
        return LLMEndpointStatus(
            configured, (*([] if configured else [NO_ENDPOINT_WARNING]), STATUS_UNAVAILABLE_WARNING)
        )
    warnings = [] if configured else [NO_ENDPOINT_WARNING]
    if plaintext:
        warnings.append(plaintext_rows_warning(plaintext))
    if unmaterialised:
        warnings.append(unmaterialised_rows_warning(unmaterialised))
    return LLMEndpointStatus(configured, tuple(warnings))


def endpoint_key_storage_configured() -> bool:
    """Whether a new endpoint key can be stored (MEMORY_ENDPOINT_ENCRYPTION_KEY is set and valid)."""
    return endpoint_cipher() is not None


async def seal_legacy_endpoint_keys(sm: async_sessionmaker[AsyncSession]) -> int:
    """Startup step: seal every legacy plaintext endpoint key and null the plaintext.

    Idempotent, and a no-op until the secret is set (one warning counts the plaintext rows left
    waiting). Never raises: a failure is logged and the plaintext stays readable, which
    ``/healthz`` keeps reporting."""
    try:
        if endpoint_cipher() is None:
            async with sm() as session:
                waiting = await summarizer_config.count_plaintext_rows(session)
            if waiting:
                logger.warn(
                    f"[MemorySummarizer] MEMORY_ENDPOINT_ENCRYPTION_KEY is unset: {waiting} "
                    "endpoint key(s) stay stored as plaintext"
                )
            return 0
        async with sm() as session, session.begin():
            sealed = await summarizer_config.seal_legacy_plaintext(session)
    except Exception as exc:  # noqa: BLE001 — boot must not depend on this step
        logger.warn(f"[MemorySummarizer] sealing legacy endpoint keys failed: {type(exc).__name__}")
        return 0
    if sealed:
        logger.info(f"[MemorySummarizer] sealed {sealed} legacy plaintext endpoint key(s)")
    return sealed
