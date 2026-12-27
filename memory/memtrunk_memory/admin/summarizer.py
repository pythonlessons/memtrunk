"""Per-user summarizer chains: the stored rows, the connection test and the endpoint key storage.

A chain row holds the concrete endpoint it stands for, sealed. A row that names a key only the gateway
holds (an inbound or provider key) is resolved by the gateway into that endpoint before it reaches
this module, so memory resolves every row the same way and never reads the gateway's key tables. The
raw apiKey is never returned or logged.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from ..shared.platform.engine import get_memory_sessionmaker
from ..ingestion.llm_endpoint_status import endpoint_key_storage_configured
from ..ingestion.summarizer import (
    SUPPORTED_SUMMARIZER_PROVIDERS,
    probe_api_summarizer,
    protocol_for_provider,
)
from ..ingestion.summarizer_resolution import (
    fallback_availability,
    llm_summarizer_available_for,
    resolve_summarizer_key_source,
)
from ..repositories.fallback_summarizer import get_fallback_masked
from ..repositories.principals import get_principals_by_ids
from ..repositories.summarizer_config import (
    EndpointKeyRequired,
    InvalidCandidateIdentity,
    StaleChainVersion,
)
from ..repositories.summarizer_config import (
    get_candidate_raw as get_summarizer_candidate_raw,
)
from ..repositories.summarizer_config import (
    get_chain as get_summarizer_chain,
)
from ..repositories.summarizer_config import (
    get_chain_raw as get_summarizer_chain_raw,
)
from ..repositories.summarizer_config import (
    list_chains_for_user as list_summarizer_chains_for_user,
)
from ..repositories.summarizer_config import (
    list_unmaterialised as list_unmaterialised_summarizer_rows,
)
from ..repositories.summarizer_config import (
    materialise_row as materialise_summarizer_row,
)
from ..repositories.summarizer_config import (
    upsert_chain as upsert_summarizer_chain,
)
from ..shared.endpoint_cipher import EndpointCipherUnavailable
from ..shared.extensions import get_prepare_candidate
from .envelope import AdminCall, AdminResult, AuditEvent, MemoryActor, MemoryAdminError

# Two tiers, one mechanism. EXTRACTION (digest/facts/procedures) runs per bounded window at
# high volume, so a fast cheap model fits. SYNTHESIS (the reduce pass over window digests, plus the
# adjudicator that decides supersede/refine across windows) is low-volume and reads summaries rather
# than turns, so a deliberately better model costs cents per session. The usefulness judge and the
# cross-model judge (crosscheck) grade recalled memory and are chains like the rest. The table is
# already keyed (userId, task, ordinal) with its own model per row, so the tier is whichever model
# an operator stores against the task; a task with no row resolves to the env-default chain.
SUMMARIZER_TASKS: tuple[str, ...] = (
    "digest",
    "facts",
    "procedures",
    "adjudicator",
    "synthesis",
    "usefulness",
    "crosscheck",
)
STORAGE_UNAVAILABLE = (
    "Endpoint key storage is not configured: set MEMORY_ENDPOINT_ENCRYPTION_KEY, then save again"
)
STALE_CHAIN = (
    "The summarizer chain changed since you read it: read the chain again, then save again"
)
CROSSCHECK_UNAVAILABLE = (
    "Crosscheck requires a priced, active own inbound key and a different Antigravity Claude model"
)


def summarizer_providers() -> frozenset[str]:
    return SUPPORTED_SUMMARIZER_PROVIDERS


async def list_chains(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """The caller's own per-task candidate chains, masked, one entry per task in
    ``SUMMARIZER_TASKS`` order; an unconfigured task gets an empty ``candidates`` list. Each entry
    carries the ``version`` of its chain, which ``put_chain`` takes as ``expectedVersion``. Each
    candidate reports ``apiKeyConfigured`` only, never the key. ``fallbackAvailable`` and
    ``fallbackModel`` say whether the instance fallback is open to the caller, and nothing more."""
    async with get_memory_sessionmaker()() as session:
        configs = await list_summarizer_chains_for_user(session, actor.user_id, SUMMARIZER_TASKS)
        fallback_available, fallback_model = await fallback_availability(session, actor.user_id)
    return AdminResult(
        {
            "configs": configs,
            "fallbackAvailable": fallback_available,
            "fallbackModel": fallback_model,
        }
    )


async def digest_available(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Whether the caller has a resolvable LLM summarizer for the digest task, by the exact
    path the consolidation worker uses."""
    return AdminResult(
        {
            "available": await llm_summarizer_available_for(
                get_memory_sessionmaker(), actor.user_id, "digest"
            )
        }
    )


async def digest_availability(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Whether an LLM digest summarizer can serve each named user, for an admin deciding a memory
    default (the "Deep memory would silently do nothing" guard), and whether one serves an
    org-wide default: only the instance fallback can, so that means a saved, enabled one.

    A master admin reaches every user; an org admin only the members of their own org, and any
    other id reads as unavailable, so the answer is no oracle for a foreign user's summarizer."""
    user_ids: list[str] = call.body["userIds"]
    sm = get_memory_sessionmaker()
    async with sm() as session:
        reachable = (
            set(user_ids)
            if actor.is_master_admin or not actor.auth_enabled
            else {
                uid
                for uid, row in (await get_principals_by_ids(session, user_ids)).items()
                if actor.org_id is not None and row.orgId == actor.org_id
            }
        )
        org_available = (
            bool(call.body["orgDefault"]) and (await get_fallback_masked(session))["enabled"]
        )
    return AdminResult(
        {
            "users": {
                uid: uid in reachable and await llm_summarizer_available_for(sm, uid, "digest")
                for uid in user_ids
            },
            "orgDefault": org_available,
        }
    )


def _chain_summary(task: str, chain: list[dict[str, Any]]) -> dict[str, Any]:
    """Non-secret audit view of a task's chain: ordinal, keySource, keyId and apiKeyConfigured per
    candidate only, never a key."""
    return {
        "task": task,
        "candidates": [
            {
                "ordinal": c["ordinal"],
                "keySource": c["keySource"],
                "keyId": c["keyId"],
                "apiKeyConfigured": c["apiKeyConfigured"],
            }
            for c in chain
        ],
    }


async def _crosscheck_candidate(cfg: dict[str, Any], user_id: str) -> Any | None:
    if (prepare := get_prepare_candidate()) is None:
        return None
    async with get_memory_sessionmaker()() as session:
        primary = await get_summarizer_chain_raw(session, user_id, "digest")
        if primary and cfg["model"] == primary[0].get("model"):
            return None
        return await prepare(session, user_id=user_id, cfg=cfg)


async def crosscheck_eligible(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Whether the candidate may be saved as the crosscheck chain: a priced, active own inbound key and
    a model other than the digest chain's first."""
    cfg = call.body["candidate"]
    return AdminResult({"eligible": await _crosscheck_candidate(cfg, actor.user_id) is not None})


async def put_chain(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Replace the caller's ordered failover chain for ONE task; the list index is the ordinal.

    The candidates arrive already validated and materialised by the gateway. Write-only-secret
    semantics for apiKey: omitted retains only this owner's same-task id's key; an explicit empty
    string clears it. Storing any key needs MEMORY_ENDPOINT_ENCRYPTION_KEY: without it the save is
    refused with 409 and nothing is stored.

    With ``expectedVersion``, a chain that no longer has that version is refused with 409. A write
    that would keep a stored key for another provider or URL is refused with 422. Both change
    nothing.
    """
    task, candidates = call.body["task"], call.body["candidates"]
    async with get_memory_sessionmaker()() as session:
        before = await get_summarizer_chain(session, actor.user_id, task)
    try:
        async with get_memory_sessionmaker()() as session, session.begin():
            chain = await upsert_summarizer_chain(
                session,
                actor.user_id,
                task,
                candidates,
                expected_version=call.body.get("expectedVersion"),
            )
    except InvalidCandidateIdentity as exc:
        raise MemoryAdminError(422, "Invalid candidate identity") from exc
    except StaleChainVersion as exc:
        raise MemoryAdminError(409, STALE_CHAIN) from exc
    except EndpointKeyRequired as exc:
        raise MemoryAdminError(422, "apiKey is required when provider or baseUrl changes") from exc
    except EndpointCipherUnavailable as exc:
        raise MemoryAdminError(409, STORAGE_UNAVAILABLE) from exc
    audit = AuditEvent(
        "user.summarizerConfig",
        "user",
        actor.user_id,
        before=_chain_summary(task, before),
        after=_chain_summary(task, chain),
    )
    return AdminResult({"task": task, "candidates": chain}, (audit,))


async def _test_crosscheck(cfg: dict[str, Any], user_id: str) -> tuple[bool, str]:
    if (prepared := await _crosscheck_candidate(cfg, user_id)) is None:
        return False, CROSSCHECK_UNAVAILABLE
    try:
        async with asyncio.timeout(30):
            await prepared.summarizer().complete_single_attempt(
                "Reply with OK.", "Connection test.", max_tokens=32, no_persist=True
            )
    except Exception:  # noqa: BLE001 — never expose provider response or credential through the probe
        return False, "Crosscheck connection test failed"
    return True, "Crosscheck connection test succeeded"


async def probe_candidate(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Live-probe ONE candidate, resolving it the same way the background consolidation resolver does
    (``resolve_summarizer_key_source``): for keySource="raw" with apiKey omitted it reuses only the
    matching owner's same-task raw candidate's key. An unresolvable key (unsupported provider, missing
    plaintext) short-circuits to a friendly message rather than probing an incompatible or absent
    endpoint. Never echoes a key."""
    task, cand = call.body["task"], dict(call.body["candidate"])
    key_provided = cand.pop("apiKeyProvided")
    started = time.perf_counter()
    if task == "crosscheck":
        ok, message = await _test_crosscheck(cand, actor.user_id)
        return AdminResult({"ok": ok, "message": message, "latencyMs": _elapsed_ms(started)})
    async with get_memory_sessionmaker()() as session:
        if cand["keySource"] == "raw" and not key_provided and cand["id"] is not None:
            saved = await get_summarizer_candidate_raw(session, actor.user_id, task, cand["id"])
            cand["apiKey"] = saved["apiKey"] if saved else None
        resolved = await resolve_summarizer_key_source(session, actor.user_id, cand)
    if resolved is None:
        if (
            cand["keySource"] == "raw"
            and cand["apiKey"]
            and cand["provider"] not in SUPPORTED_SUMMARIZER_PROVIDERS
        ):
            return AdminResult(
                {"ok": False, "message": f"unsupported provider: {cand['provider']}"}
            )
        return AdminResult({"ok": False, "message": "summarizer key could not be resolved"})
    provider, base_url, api_key, _via_gateway = resolved
    ok, message = await probe_api_summarizer(
        base_url=base_url,
        api_key=api_key,
        model=cand["model"],
        protocol=protocol_for_provider(provider),
        # Only the raw keySource carries a member-supplied base into the probe; provider-key and
        # inbound-key resolve system bases (admin key / instance gateway).
        guard_base_url=cand["keySource"] == "raw",
    )
    return AdminResult({"ok": ok, "message": message, "latencyMs": _elapsed_ms(started)})


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def storage_configured() -> bool:
    return endpoint_key_storage_configured()


async def pending_endpoint_rows() -> list[dict[str, Any]]:
    """Chain rows that name a gateway-held key and still hold no endpoint key."""
    async with get_memory_sessionmaker()() as session:
        return await list_unmaterialised_summarizer_rows(session)


async def store_endpoint(
    *,
    user_id: str,
    task: str,
    candidate_id: str,
    provider: str,
    base_url: str | None,
    api_key: str,
) -> bool:
    """Seal *api_key* onto the chain row if it still holds none; False when another process won."""
    async with get_memory_sessionmaker()() as session, session.begin():
        return await materialise_summarizer_row(
            session,
            user_id=user_id,
            task=task,
            candidate_id=candidate_id,
            provider=provider,
            base_url=base_url,
            api_key=api_key,
        )
