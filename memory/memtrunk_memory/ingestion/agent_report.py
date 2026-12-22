"""Opt-in, single-attempt collection of completed subagent reports."""

import asyncio
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Final, Literal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.platform.engine import get_memory_sessionmaker
from ..shared.models import MemoryPrincipal
from ..shared.models import SessionMemory
from ..repositories import session_memory
from ..shared.platform.logs import logger
from ..shared.platform.periodic import (
    run_periodic,
    start_periodic,
    stop_periodic,
    touch_heartbeat,
)
from ..shared.gateway_policy import current_policy
from ..shared.pricing_catalog import get_effective_pricing
from ..repositories import agent_report as repository
from ..repositories import attempt_fence, summarizer_config
from ..shared.runtime_config import bool_setting, get_settings, optional_float_setting
from .adjudicator import DAILY_LLM_SPEND_CAP_USD
from .agent_report_facts import FACTS_VERSION, ReportFactsJob, extract_report_facts
from .agent_report_prompt import (
    AGENT_REPORT_VERSION,
    MAX_TOKENS,
    SELECTION_VERSION,
    SYSTEM,
    build_prompt,
    parse_reply,
)
from .attempt_guard import MIN_COST_USD, guarded_attempt
from .consolidation import _apply_worker_statement_timeout, _queue_settings
from .consolidation_throttle import RateLimiter
from .spend_meter import spend_meter_scope
from .subagent_turn_facts import TurnFactsJob, run_subagent_turn_facts
from .summarizer import ApiSummarizer
from .summarizer_resolution import resolve_summarizer_key_source

MAX_SOURCE_ROWS = 2_000
MAX_RUNS_PER_TICK = 5
MAX_TRIAGE_PER_TICK = 100
SKIP_BATCH = 10
PAGE_SIZE = 25
MAX_OWNERS = 25
CALL_TIMEOUT_S = 30.0
ABANDON_AFTER = timedelta(days=7)
_LABEL = "MemoryAgentReport"

Outcome = Literal["paid", "skipped", "deferred"]
PAID: Final[Outcome] = "paid"
SKIPPED: Final[Outcome] = "skipped"
DEFERRED: Final[Outcome] = "deferred"

_owner_cursor = ""
_task: asyncio.Task | None = None


@dataclass(frozen=True, slots=True)
class _Candidate:
    cfg: dict[str, Any]
    model: str
    provider: str
    base: str
    key: str = field(repr=False)
    pricing: dict[str, float]


def _iso(moment: datetime) -> str:
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def enabled() -> bool:
    return bool_setting(
        "memoryAgentReportedEnabled", default=get_settings().memory_agent_reported_enabled
    )


def capture_enabled() -> bool:
    return current_policy().sessionCaptureEnabled


def _gates() -> bool:
    return get_settings().auth_enabled and enabled() and capture_enabled()


async def _resolve_candidate(
    sm: async_sessionmaker[AsyncSession], user_id: str
) -> _Candidate | None:
    """The owner's single supported provider candidate, or None (no claim, no reservation)."""
    async with sm() as session:
        chain = await summarizer_config.get_chain_raw(session, user_id, "digest")
        if not chain or chain[0].get("keySource") != "inbound-key":
            return None
        cfg = chain[0]
        model = cfg.get("model")
        if (
            not isinstance(model, str)
            or not model.startswith("antigravity/claude-")
            or not cfg.get("id")
        ):
            return None
        resolved = await resolve_summarizer_key_source(session, user_id, cfg)
    if not resolved or resolved[0] != "anthropic" or not resolved[3]:
        return None
    pricing = get_effective_pricing("anthropic", model)
    if not pricing or any(
        not isinstance(pricing.get(k), (float, int))
        or not math.isfinite(pricing[k])
        or pricing[k] <= 0
        for k in ("input", "output")
    ):
        return None
    provider, base, key, _via_gateway = resolved
    return _Candidate(cfg, model, provider, base or "", key or "", pricing)


async def _process(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    run: session_memory.AgentRunKey,
    candidate: _Candidate,
    idle_before: str,
    now: datetime,
    limiter: RateLimiter,
) -> Outcome:
    """PAID only once the run reached the claim decision; skips and deferrals are free."""
    subject = attempt_fence.subject_key(
        AGENT_REPORT_VERSION, run.session_id, run.agent_id, run.project
    )
    stamp_iso = _iso(now)
    async with sm() as session:
        consent = await repository.enrollment(session, user_id=user_id, project=run.project)
        if not consent:
            return DEFERRED
        state = await repository.fence_state(
            session, user_id=user_id, subject_key=subject, now_iso_value=stamp_iso
        )
        if state == "live":
            return DEFERRED
        if state == "terminal":
            await _skip(session, user_id, run, consent, stamp_iso, "fence_spent")
            return SKIPPED
        turns = await repository.source_turns(
            session,
            user_id=user_id,
            run=run,
            consent=consent,
            idle_before=idle_before,
            limit=MAX_SOURCE_ROWS,
        )
        if not turns:
            if run.newest_ts < _iso(now - ABANDON_AFTER):
                await _skip(session, user_id, run, consent, stamp_iso, "abandoned")
                return SKIPPED
            logger.debug("[MemoryAgentReport] deferred: incomplete_run")
            return DEFERRED
        if not (prompt := build_prompt(turns)):
            await _apply_stamp_timeout(session)
            if (
                await repository.enrollment(
                    session, user_id=user_id, project=run.project, lock=True
                )
                == consent
            ):
                stamped = await session_memory.stamp_agent_report(
                    session,
                    user_id=user_id,
                    memory_ids=[t["id"] for t in turns],
                    stamp_iso=stamp_iso,
                )
                if stamped == len(turns):
                    await session.commit()
            logger.debug("[MemoryAgentReport] skipped: invalid_input")
            return SKIPPED
    pricing = candidate.pricing
    reservation = max(
        MIN_COST_USD,
        (
            (len((SYSTEM + prompt).encode("utf-8")) + 1024) * pricing["input"]
            + MAX_TOKENS * pricing["output"]
        )
        / 1_000_000,
    )
    cap = optional_float_setting(
        "dailyDigestSpendCapUsd", env_default=DAILY_LLM_SPEND_CAP_USD, lo=0.0, hi=1_000_000.0
    )
    if not math.isfinite(cap) or cap <= 0:
        return DEFERRED
    await limiter.acquire()

    async def owner_unchanged(*, check_source: bool) -> bool:
        if not _gates():
            return False
        async with sm() as session:
            current_chain = await summarizer_config.get_chain_raw(session, user_id, "digest")
            if not current_chain or current_chain[0] != candidate.cfg:
                return False
            if (
                await repository.enrollment(session, user_id=user_id, project=run.project)
                != consent
            ):
                return False
            return not check_source or (
                await repository.source_turns(
                    session,
                    user_id=user_id,
                    run=run,
                    consent=consent,
                    idle_before=idle_before,
                    limit=MAX_SOURCE_ROWS,
                )
                == turns
            )

    async def eligible() -> bool:
        return await owner_unchanged(check_source=True)

    if not await eligible():
        return DEFERRED
    summarizer = ApiSummarizer(
        base_url=candidate.base,
        api_key=candidate.key,
        model=candidate.model,
        protocol=candidate.provider,
    )

    async def call() -> str | None:
        if not await eligible():
            return None
        async with asyncio.timeout(CALL_TIMEOUT_S):
            return parse_reply(
                await asyncio.create_task(
                    summarizer.complete_single_attempt(
                        SYSTEM, prompt, max_tokens=MAX_TOKENS, no_persist=True
                    )
                )
            )

    report_id: int | None = None

    async def persist(session: AsyncSession, content: str | None) -> None:
        nonlocal report_id
        if not content or not _gates():
            return
        await _apply_stamp_timeout(session)
        report_id = await repository.persist(
            session,
            user_id=user_id,
            run=run,
            consent=consent,
            idle_before=idle_before,
            turns=turns,
            content=content,
            subject_key=subject,
            provenance={
                "selectionVersion": SELECTION_VERSION,
                "promptVersion": AGENT_REPORT_VERSION,
                "resolvedProvider": candidate.provider,
                "resolvedModel": candidate.model,
                "candidateId": candidate.cfg["id"],
            },
        )

    with spend_meter_scope():
        outcome = await guarded_attempt(
            sm,
            user_id=user_id,
            family="agent-report",
            subject_key=subject,
            max_attempts=1,
            request_prices_usd=[reservation],
            daily_cap_usd=cap,
            family_share_pct=10.0,
            candidate_count=1,
            call=call,
            persist=persist,
            session_id=run.session_id,
            project=run.project,
        )
    if (
        outcome.status == "completed"
        and (content := outcome.value)
        and report_id is not None
        and (session_id := run.session_id)
    ):
        await _mine_report(
            sm,
            lambda: ReportFactsJob(
                user_id=user_id,
                project=run.project,
                session_id=session_id,
                report_id=report_id,
                content=content,
                ts=run.newest_ts,
                subject_key=attempt_fence.subject_key(
                    FACTS_VERSION, run.session_id, run.agent_id, run.project
                ),
                consent=consent,
                pricing=pricing,
                cap=cap,
                source_origins=frozenset(t["originClass"] for t in turns),
            ),
            summarizer=summarizer,
            eligible=lambda: owner_unchanged(check_source=False),
            limiter=limiter,
        )
        await _mine_turn_facts(
            sm,
            lambda: TurnFactsJob(
                user_id=user_id,
                project=run.project,
                session_id=session_id,
                agent_id=run.agent_id,
                report_id=report_id,
                turn_ids=[t["id"] for t in turns],
                ts=run.newest_ts,
                consent=consent,
                model=candidate.model,
                pricing=pricing,
                cap=cap,
                source_origins=frozenset(t["originClass"] for t in turns),
            ),
            summarizer=summarizer,
            eligible=lambda: owner_unchanged(check_source=False),
            limiter=limiter,
        )
    return PAID


async def _mine_report(
    sm: async_sessionmaker[AsyncSession],
    make_job: Callable[[], ReportFactsJob],
    *,
    summarizer: ApiSummarizer,
    eligible: Callable[[], Awaitable[bool]],
    limiter: RateLimiter,
) -> None:
    """Run the facts stage after the report row committed. A failure never reaches the report.

    *make_job* runs inside the guard, so an error while it builds the job stays local too.
    """
    try:
        status = await extract_report_facts(
            sm, make_job(), summarizer=summarizer, eligible=eligible, limiter=limiter
        )
        logger.debug(f"[{_LABEL}] report facts stage: {status}")
    except Exception as exc:  # noqa: BLE001 — the report row already committed
        logger.warn(f"[{_LABEL}] report facts stage failed: {type(exc).__name__}")


async def _mine_turn_facts(
    sm: async_sessionmaker[AsyncSession],
    make_job: Callable[[], TurnFactsJob],
    *,
    summarizer: ApiSummarizer,
    eligible: Callable[[], Awaitable[bool]],
    limiter: RateLimiter,
) -> None:
    """Run the subagent turn-facts stage after the report row committed. A failure never reaches it.

    *make_job* runs inside the guard, so an error while it builds the job stays local too.
    """
    try:
        status = await run_subagent_turn_facts(
            sm, make_job(), summarizer=summarizer, eligible=eligible, limiter=limiter
        )
        logger.debug(f"[{_LABEL}] subagent turn facts stage: {status}")
    except Exception as exc:  # noqa: BLE001 — the report row already committed
        logger.warn(f"[{_LABEL}] subagent turn facts stage failed: {type(exc).__name__}")


async def _apply_stamp_timeout(session: AsyncSession) -> None:
    """Run the rest of this transaction at the worker statement timeout.

    The memory pool default of 5 s is too short for a stamp that waits on a row lock held by
    a concurrent stamper. The report write runs inside the attempt fence settle transaction at
    the same 5 s default. A slow write there would roll back the settle and lose a paid report.
    Call it after the settle statements, because it applies only to the statements that
    follow."""
    await _apply_worker_statement_timeout(
        session, int(_queue_settings()["consolidationStatementTimeoutMs"])
    )


async def _skip(
    session: AsyncSession,
    user_id: str,
    run: session_memory.AgentRunKey,
    consent: str,
    stamp_iso: str,
    reason: str,
    *,
    project_scoped: bool = True,
) -> None:
    await _apply_stamp_timeout(session)
    stamped = await repository.skip_run(
        session,
        user_id=user_id,
        run=run,
        consent=consent,
        stamp_iso=stamp_iso,
        project_scoped=project_scoped,
        limit=MAX_SOURCE_ROWS,
    )
    await session.commit()
    if stamped:
        logger.debug("[MemoryAgentReport] skipped: " + reason)


async def run_agent_report_tick(
    sm: async_sessionmaker[AsyncSession], *, now: datetime | None = None
) -> int:
    """Returns the paid-decision run-units examined (the global per-tick bound)."""
    global _owner_cursor
    if not _gates():
        return 0
    now = now or datetime.now(UTC)
    idle_before = _iso(now - timedelta(minutes=15))
    async with sm() as session:
        owners = (
            await session.scalars(
                select(MemoryPrincipal.userId)
                .where(
                    MemoryPrincipal.enabled.is_(True),
                    repository.may_consent(),
                    MemoryPrincipal.userId > _owner_cursor,
                )
                .order_by(MemoryPrincipal.userId)
                .limit(MAX_OWNERS)
            )
        ).all()
        if not owners:
            _owner_cursor = ""
            owners = (
                await session.scalars(
                    select(MemoryPrincipal.userId)
                    .where(MemoryPrincipal.enabled.is_(True), repository.may_consent())
                    .order_by(MemoryPrincipal.userId)
                    .limit(MAX_OWNERS)
                )
            ).all()
    examined = triage = 0
    limiter = RateLimiter(max_rpm=5)
    for user_id in owners:
        _owner_cursor = user_id
        touch_heartbeat(_LABEL)
        async with sm() as session:
            consent = await repository.owner_consent(session, user_id=user_id)
        if not consent:
            continue
        async with sm() as session:
            preconsent = await session_memory.pending_agent_runs(
                session,
                user_id=user_id,
                idle_before=idle_before,
                oldest_before=consent,
                limit=SKIP_BATCH,
            )
        for run in preconsent:
            if triage >= MAX_TRIAGE_PER_TICK:
                return examined
            triage += 1
            async with sm() as session:
                await _skip(
                    session,
                    user_id,
                    run,
                    consent,
                    _iso(now),
                    "pre_consent",
                    project_scoped=False,
                )
        async with sm() as session:
            orphan_ids = await session_memory.unreconstructable_pending_ids(
                session, user_id=user_id, limit=PAGE_SIZE
            )
        if orphan_ids:
            async with sm() as session, session.begin():
                await _apply_stamp_timeout(session)
                for memory_id in orphan_ids:
                    if triage >= MAX_TRIAGE_PER_TICK:
                        break
                    triage += 1
                    source = (
                        await session.execute(
                            select(SessionMemory.project, SessionMemory.ts).where(
                                SessionMemory.id == memory_id, SessionMemory.userId == user_id
                            )
                        )
                    ).first()
                    if (
                        source
                        and source.ts < idle_before
                        and await repository.enrollment(
                            session, user_id=user_id, project=source.project, lock=True
                        )
                    ):
                        await session_memory.stamp_agent_report(
                            session,
                            user_id=user_id,
                            memory_ids=[memory_id],
                            stamp_iso=_iso(now),
                        )
                        logger.debug("[MemoryAgentReport] skipped: unreconstructable")
        if examined >= MAX_RUNS_PER_TICK or triage >= MAX_TRIAGE_PER_TICK:
            return examined
        candidate = await _resolve_candidate(sm, user_id)
        if candidate is None:
            continue
        async with sm() as session:
            projects = await repository.enrolled_projects(
                session,
                user_id=user_id,
                projects=await session_memory.pending_agent_projects(session, user_id=user_id),
            )
        offset = 0
        seen: set[tuple[str | None, str, str | None]] = set()
        while projects and examined < MAX_RUNS_PER_TICK and triage < MAX_TRIAGE_PER_TICK:
            async with sm() as session:
                page = await session_memory.pending_agent_runs(
                    session,
                    user_id=user_id,
                    idle_before=idle_before,
                    projects=projects,
                    oldest_not_before=consent,
                    limit=PAGE_SIZE,
                    offset=offset,
                )
            for run in page:
                if examined >= MAX_RUNS_PER_TICK or triage >= MAX_TRIAGE_PER_TICK:
                    break
                if (key := (run.session_id, run.agent_id, run.project)) in seen:
                    offset += 1
                    continue
                seen.add(key)
                triage += 1
                try:
                    outcome = await _process(
                        sm,
                        user_id=user_id,
                        run=run,
                        candidate=candidate,
                        idle_before=idle_before,
                        now=now,
                        limiter=limiter,
                    )
                except Exception:  # noqa: BLE001 — no source content or exception carrier may reach logs
                    logger.warn("[MemoryAgentReport] run unavailable")
                    outcome = PAID
                if outcome == PAID:
                    examined += 1
                touch_heartbeat(_LABEL)
            if len(page) < PAGE_SIZE:
                break
        if examined >= MAX_RUNS_PER_TICK or triage >= MAX_TRIAGE_PER_TICK:
            return examined
    return examined


async def _tick() -> int:
    return await run_agent_report_tick(get_memory_sessionmaker())


def start_agent_report() -> None:
    global _task
    _task = start_periodic(
        _task,
        run_periodic(
            _tick,
            lambda: 60.0,
            label=_LABEL,
            fail_verb="tick unavailable",
            initial_delay=45.0,
        ),
        start_log="[MemoryAgentReport] background worker started",
    )


async def stop_agent_report() -> None:
    global _task
    await stop_periodic(_task)
    _task = None


def effective_daily_digest_cap_usd() -> float:
    return optional_float_setting(
        "dailyDigestSpendCapUsd", env_default=DAILY_LLM_SPEND_CAP_USD, lo=0.0, hi=1_000_000.0
    )
