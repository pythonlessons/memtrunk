"""Per-user summarizer resolution + failover (relocated from consolidation.py)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypeVar

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import digest_spend, fallback_summarizer
from ..shared.models import MemoryPrincipal
from ..shared.platform.logs import logger
from ..shared.runtime_config import get_settings
from . import digest_cap
from .consolidation_memory_gate import MemoryGateDiscard
from .summarizer import (
    SUPPORTED_SUMMARIZER_PROVIDERS,
    ApiSummarizer,
    ExtractiveSummarizer,
    Summarizer,
    SummarizerPermanentError,
    adjudication_capable,
    build_api_summarizer,
    build_summarizer_from_config,
    get_summarizer,
    instance_gateway_url,
    normalize_provider_base_url,
)


async def resolve_summarizer_key_source(
    session: AsyncSession, user_id: str, cfg: dict[str, Any]
) -> tuple[str, str | None, str, bool] | None:
    """Resolve a summarizer config's (provider, base_url, api_key, via_gateway) per its
    ``keySource``. NEVER raises: any lookup failure, missing key,
    unsupported provider/type, or empty key returns None so the caller fails open (the
    background resolver falls back to ``get_summarizer()``; the self-service Test route reports
    ``ok: False``).

    Every row carries its own endpoint key, so nothing is looked up in the host. ``"raw"`` is a
    pasted key, ``"provider-key"`` and ``"inbound-key"`` are rows the gateway materialised from a
    key it holds: a ``provider-key`` row is a concrete provider endpoint (its owner
    must still be an enabled master admin, checked on the mirrored principal, so demoting an
    admin stops their copy of the shared key), and an ``inbound-key`` row is the instance
    gateway authenticated as the user's memory-origin key, an ordinary proxy-key request whose
    spend gate, budgets and ledger apply to the owner and whose flag keeps the call out of
    capture and recall. *via_gateway* is True only for ``inbound-key`` — the one branch whose
    resolved base_url is the instance gateway by construction.
    """
    try:
        key_source = cfg.get("keySource") or "raw"
        provider, api_key = cfg.get("provider"), cfg.get("apiKey")
        if key_source == "inbound-key":
            return ("anthropic", instance_gateway_url(), api_key, True) if api_key else None
        if key_source not in ("raw", "provider-key"):
            return None
        if key_source == "provider-key" and not await _provider_key_owner_permitted(
            session, user_id, owner_scoped=cfg.get("ownerScoped") is True
        ):
            return None
        if provider not in SUPPORTED_SUMMARIZER_PROVIDERS or not api_key:
            return None
        # Normalize here too so the Test-button probe (which consumes this tuple directly)
        # matches the consolidation path, which normalizes via build_summarizer_from_config ->
        # build_api_summarizer (e.g. a gemini baseUrl gets the OpenAI-compat /openai suffix).
        return provider, normalize_provider_base_url(provider, cfg.get("baseUrl")), api_key, False
    except Exception as exc:  # noqa: BLE001 — a resolver must never raise
        logger.warn(f"[MemoryConsolidation] key-source resolution failed: {type(exc).__name__}")
        return None


async def _provider_key_owner_permitted(
    session: AsyncSession, user_id: str, *, owner_scoped: bool
) -> bool:
    """A shared provider key's copy needs an enabled master admin; a copy of the user's own key
    (``owner_scoped``, set only by the gateway after checking ownership) needs only an enabled
    principal."""
    if not get_settings().auth_enabled:
        return True
    conditions = [MemoryPrincipal.userId == user_id, MemoryPrincipal.enabled.is_(True)]
    if not owner_scoped:
        conditions.append(MemoryPrincipal.role == "master_admin")
    permitted = await session.scalar(select(MemoryPrincipal.userId).where(*conditions))
    if permitted is None:
        logger.warn("[MemoryConsolidation] shared provider key owner not permitted")
    return permitted is not None


async def _summarizer_for_cfg(
    session: AsyncSession, user_id: str, cfg: dict[str, Any]
) -> tuple[Summarizer | None, str | None]:
    """The summarizer one stored candidate row stands for, or ``(None, issue)`` when it cannot be
    built (partial config, no key yet, unsupported provider, owner not permitted)."""
    if cfg.get("keySource", "raw") == "raw":
        built = build_summarizer_from_config(cfg, user_id=user_id)
        return (built, None) if built is not None else (None, "invalid_raw_config")
    if not cfg.get("model"):
        return None, "missing_model"
    resolved = await resolve_summarizer_key_source(session, user_id, cfg)
    if resolved is None:
        return None, "unresolved_key_source"
    provider, base_url, api_key, via_gateway = resolved
    return build_api_summarizer(
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        model=cfg["model"],
        max_tokens=cfg.get("maxTokens"),
        key_id=(cfg.get("keyId") or "") if not via_gateway else "",
        user_id=user_id,
    ), None


async def _candidate_chain(
    session: AsyncSession, user_id: str, task: str
) -> tuple[list[Summarizer], bool]:
    """The per-(user, task) candidates, WITHOUT the tail the caller appends, and whether the user
    stored a candidate, also one that fails to build.

    A stored override chain is built exactly as before, skipping any candidate that fails to
    build. A user with no stored row for this task gets no candidates here and falls through
    to the tail.
    """
    from ..repositories.summarizer_config import get_chain_raw  # noqa: PLC0415

    rows = await get_chain_raw(session, user_id, task)
    return [
        built for cfg in rows if (built := (await _summarizer_for_cfg(session, user_id, cfg))[0])
    ], bool(rows)


# The local engine sets this while it runs. It holds a user who configured an LLM summarizer to
# that summarizer: a job that the LLM cannot serve stays queued, and no extractive digest replaces
# it. The service never sets it. There the chain keeps the extractive tail, except for the digest
# of a user who stored a summarizer or whom a fallback serves (see _chain).
LLM_DIGESTS_ONLY: ContextVar[bool] = ContextVar("llm_digests_only", default=False)


@dataclass(frozen=True, slots=True)
class _Fallback:
    summarizer: Summarizer
    cap_usd: float


async def _entitled_fallback(
    session: AsyncSession, user_id: str, seed: ApiSummarizer | None
) -> _Fallback | None:
    """The instance fallback *user_id* may be served from, whatever their spend, or None.

    A saved row decides alone (disabled, keyless, ownerless or capped at 0 means no fallback,
    never a fall through to the environment). With no row, the environment's LLM default stands in
    as the seed, capped at the default. Either way the user must be entitled (``user_entitled``)."""
    if not await fallback_summarizer.user_entitled(session, user_id):
        return None
    if (row := await fallback_summarizer.get_fallback_raw(session)) is None:
        return (
            _Fallback(seed, fallback_summarizer.DEFAULT_DAILY_CAP_USD) if seed is not None else None
        )
    if not await fallback_summarizer.row_serves(session, row):
        return None
    return _Fallback(
        build_api_summarizer(
            provider=row["provider"],
            base_url=row["baseUrl"],
            api_key=row["apiKey"],
            model=row["model"],
            guard_base_url=row["keySource"] == "raw",
            key_id=row["keyId"] or "",
            user_id=user_id,
        ),
        row["dailyCapUsd"],
    )


async def _under_daily_cap(
    sm: async_sessionmaker[AsyncSession], session: AsyncSession, user_id: str, cap_usd: float
) -> bool:
    """Whether *user_id*'s estimated spend today is below *cap_usd*; a failed read errs toward
    not spending the instance owner's money."""
    try:
        spent = await digest_spend.get_daily_cost(
            sm, user_id=user_id, bucket_day=datetime.now(UTC).strftime("%Y-%m-%d"), session=session
        )
    except Exception as exc:  # noqa: BLE001 — err toward NOT spending (fail-safe)
        logger.warn(f"[MemoryConsolidation] fallback budget lookup failed: {type(exc).__name__}")
        return False
    return spent < cap_usd


async def fallback_cap_reached(
    sm: async_sessionmaker[AsyncSession], user_id: str
) -> tuple[float, float] | None:
    """``(spent, cap)`` in USD when *user_id*'s fallback summarizer has spent its daily cap today,
    else None. A failed read raises, so a caller never mistakes it for "under the cap"."""
    default = get_summarizer()
    async with sm() as session:
        fallback = await _entitled_fallback(
            session, user_id, default if isinstance(default, ApiSummarizer) else None
        )
        if fallback is None:
            return None
        spent = await digest_spend.get_daily_cost(
            sm, user_id=user_id, bucket_day=datetime.now(UTC).strftime("%Y-%m-%d"), session=session
        )
    return (spent, fallback.cap_usd) if spent >= fallback.cap_usd else None


def _tail(
    default: Summarizer | None, fallback: _Fallback | None, *, keep_turns: bool = False
) -> list[Summarizer]:
    """What follows a user's own candidates: the fallback when one serves, then the instance's
    non-LLM default. An LLM default that cannot serve this user is replaced by the extractive
    degraded path, so a user with no access keeps getting digests. *keep_turns* drops every
    non-LLM summarizer: its digest holds no facts and stamps the turns, so no later LLM run
    reads them."""
    tail = [fallback.summarizer] if fallback is not None else []
    if keep_turns:
        return tail
    if isinstance(default, ApiSummarizer):
        if fallback is None and not LLM_DIGESTS_ONLY.get():
            tail.append(ExtractiveSummarizer())
    elif default is not None:
        tail.append(default)
    return tail


async def _chain(
    sm: async_sessionmaker[AsyncSession],
    session: AsyncSession,
    user_id: str,
    task: str,
    default: Summarizer | None,
    *,
    respect_cap: bool,
) -> list[Summarizer]:
    candidates, stored = await _candidate_chain(session, user_id, task)
    seed = default if isinstance(default, ApiSummarizer) else None
    fallback = await _entitled_fallback(session, user_id, seed)
    if fallback is not None and respect_cap and not await _under_daily_cap(
        sm, session, user_id, fallback.cap_usd
    ):
        fallback = None
    if fallback is not None:
        digest_cap.limit_candidate(fallback.summarizer, fallback.cap_usd)
    keep_turns = task == "digest" and (stored or fallback is not None)
    return [*candidates, *_tail(default, fallback, keep_turns=keep_turns)]


async def resolve_summarizer_for_user(
    sm: async_sessionmaker[AsyncSession],
    user_id: str,
    task: str,
    *,
    session: AsyncSession | None = None,
    respect_cap: bool = True,
) -> list[Summarizer]:
    """Per-user, per-task summarizer CANDIDATE CHAIN resolution, with failover.

    Builds one Summarizer per stored candidate (in ordinal order) via
    ``_summarizer_for_cfg``, SKIPPING any candidate that fails to build (deleted
    key, unsupported provider, partial config — never crashes), then appends the instance
    fallback LLM only for a user entitled to it whose estimated spend today is below its daily cap
    (``respect_cap``; readiness questions pass False, since a cap is a throttle, not an absence),
    then the instance's non-LLM default. The ``digest`` chain has no non-LLM default for a user
    who stored a candidate, or whom a fallback serves in this chain (see ``_tail``). The saved
    fallback is read on every call, so an admin change applies to the next job. Any failure of the
    whole resolve closes toward the non-LLM default.

    The tail may be empty (no summarizer configured at all), so callers must treat an empty chain
    as "skip this item this tick" — the unchanged fail-open semantics from when this returned
    ``None``.

    *session*: when given, the lookup runs on it directly instead of opening a
    separate one.
    """
    default = get_summarizer()
    try:
        if session is not None:
            return await _chain(sm, session, user_id, task, default, respect_cap=respect_cap)
        async with sm() as owned:
            return await _chain(sm, owned, user_id, task, default, respect_cap=respect_cap)
    except Exception as exc:  # noqa: BLE001 — a failed lookup cannot prove entitlement: close
        logger.warn(
            f"[MemoryConsolidation] per-user summarizer chain lookup failed: {type(exc).__name__}"
        )
        return _tail(default, None)


async def fallback_availability(session: AsyncSession, user_id: str) -> tuple[bool, str | None]:
    """Whether a saved instance fallback is open to *user_id*, and the model it would use: what a
    user may be told about it, and nothing else. The environment seed still serves the resolver but
    is not advertised, so this agrees with ``inject_ready``."""
    row = await fallback_summarizer.serving_fallback(session, user_id)
    return (row is not None, row["model"] if row is not None else None)


def _is_llm_summarizer(candidate: object) -> bool:
    """True iff *candidate* actually calls an LLM (vs the deterministic extractive
    default or the test fake) — the unit of the Deep-memory enable guard."""
    return isinstance(candidate, ApiSummarizer)


async def llm_summarizer_available_for(
    sm: async_sessionmaker[AsyncSession], user_id: str, task: str = "digest"
) -> bool:
    """True when *user_id*'s resolved summarizer chain for *task* holds at least one
    LLM summarizer — i.e. Deep memory's LLM extraction can actually run (the enable
    HARD-BLOCK + the Memory overview's summarizerLlmConfigured signal).

    Reuses the worker's EXACT resolution path (resolve_summarizer_for_user) so the
    enable guard, the UI signal, and what the worker actually runs can never disagree.
    Implements the guard's OR naturally: the instance fallback (for a user entitled to it) OR a
    valid per-user config of any keySource contributes an LLM candidate; the fallback counts
    whatever the user has spent today. The ``digest`` task is the pipeline ENTRY
    stage — gating on it is necessary and sufficient. Fail-safe:
    resolve_summarizer_for_user never raises (a failed lookup closes toward the non-LLM default).
    """
    candidates = await resolve_summarizer_for_user(sm, user_id, task, respect_cap=False)
    return any(_is_llm_summarizer(c) for c in candidates)


async def adjudication_available_for(sm: async_sessionmaker[AsyncSession], user_id: str) -> bool:
    """True when *user_id*'s resolved adjudicator-task summarizer chain holds at least one
    adjudication-capable candidate — i.e. the LLM dedup adjudicator can actually
    run, rather than fail-opening every pair to DISTINCT.

    Reproduces adjudicate()'s EXACT gate — the same resolve_summarizer_for_user("adjudicator")
    read narrowed by the same adjudication_capable() — so the operator-facing signal and what
    the ingest tick actually does can never disagree. That narrowing is deliberately NOT
    _is_llm_summarizer (the Deep-memory predicate): the two sets differ on
    FakeSummarizer, which adjudicates deterministically without being an LLM, and on any LLM
    summarizer that exposes no complete_adjudication seam. Fail-safe:
    resolve_summarizer_for_user never raises (a failed lookup closes toward the non-LLM default).
    """
    candidates = await resolve_summarizer_for_user(sm, user_id, "adjudicator", respect_cap=False)
    return bool(adjudication_capable(candidates))


_T = TypeVar("_T")
# Generic over the candidate type so a caller may pass a NARROWED chain (e.g.
# summarizer.adjudication_capable()'s AdjudicationCapable list) and still call the method
# that narrowing proved present; the driver itself only iterates and counts.
_C = TypeVar("_C")


async def _run_with_failover_served(
    candidates: list[_C], task: str, fn: Callable[[_C], Awaitable[_T]]
) -> tuple[_T, _C]:
    """Run *fn* against each summarizer in *candidates* in order (failover) and
    return ``(value, served_candidate)``.

    The served candidate is what a caller bases its charge on: whether an LLM actually
    answered, not whether the chain merely held one.

    Each candidate after a failed one is tried, with the two exceptions below. Whether a
    materialised key is still usable (its parent key disabled, expired or deleted, its owner's
    budget spent) is the gateway's answer to the call itself (401 or 429 before any dispatch, so
    nothing is spent), and both are transient errors that advance the chain.

    When a non-LLM candidate serves after an LLM one failed, one content-free ``degraded`` line
    (task and served kind only) says the result is deterministic output.

    Advances to the next candidate on any TRANSIENT or unclassified error —
    default fail-open toward the tail that ``resolve_summarizer_for_user``
    appended last — and STOPS immediately on a ``SummarizerPermanentError`` (a
    payload fault identical on every candidate, e.g. 400/413/422: retrying a
    different candidate with the same payload cannot help). It also stops on a
    ``MemoryGateDiscard``, which *fn* raises when the consent is gone or unread:
    no other candidate may get the payload then. Re-raises the last
    attempted candidate's error when none succeeds, so the per-tick try/except still
    skips the item gracefully (a digest is retried next tick). Logs one masked failover
    line per advance — never a key, prompt, or response. *candidates* must be non-empty
    (callers guard the empty chain).
    """
    n = len(candidates)
    last_error: Exception | None = None
    llm_passed_over = False
    for i, candidate in enumerate(candidates):
        try:
            value = await fn(candidate)
        except (SummarizerPermanentError, MemoryGateDiscard):
            raise
        except Exception as exc:  # noqa: BLE001 — transient/unknown: advance the chain
            logger.warn(
                f"[MemoryConsolidation] summarizer failover task={task} "
                f"candidate {i + 1}/{n} -> {type(exc).__name__} "
                f"status={getattr(exc, 'status', None)}"
            )
            last_error = exc
            llm_passed_over |= _is_llm_summarizer(candidate)
            continue
        if llm_passed_over and not _is_llm_summarizer(candidate):
            logger.warn(f"[MemoryConsolidation] summarizer degraded task={task} served=non_llm")
        return value, candidate
    if last_error is not None:
        raise last_error
    raise RuntimeError("no summarizer candidates")  # unreachable — callers guard


async def _run_with_failover(
    candidates: list[_C], task: str, fn: Callable[[_C], Awaitable[_T]]
) -> _T:
    """``_run_with_failover_served`` for callers that need only the value."""
    return (await _run_with_failover_served(candidates, task, fn))[0]
