"""Opt-in typed-memory extraction from one committed agent report.

After the worker commits an ``agent_reported`` row, this stage asks the report owner's digest
candidate for typed claims and stores them as ``semantic`` and ``procedural`` rows through the
shared dedup path. The derived rows carry the report project, ``originClass="agent"`` and
``sourceIds=[report_id]``. They carry no ``sessionId``. The report row never changes.

The stage fails open. A failed extraction never fails, retries or removes the report. The fence
allows one attempt per run, so a failed extraction is not repeated.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import agent_report as report_repository
from ..repositories.erase_guard import SourceErasedError, require_sources
from ..repositories.restatement import require_targets
from ..shared.models import MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES
from ..shared.platform.logs import logger
from ..shared.runtime_config import agent_report_facts_enabled
from ..shared.text_scrub import scrub_derived_text
from .attempt_guard import MIN_COST_USD, guarded_attempt
from .consolidation import (
    _DECISION_CONFIDENCE,
    _apply_worker_statement_timeout,
    _keep_claim,
    _known_facts_for_digest,
    _plan_hooks,
    _queue_settings,
    fact_quality_gate_enabled,
)
from .consolidation_throttle import RateLimiter
from .ingest_apply import apply_ingest_plan
from .ingest_plan import plan_tiers
from .job_send_scope import gated, ineligible_when_refused, memory_send_scope
from .spend_meter import spend_meter_scope
from .summarizer import (
    ApiSummarizer,
    _digest_user_prompt,
    _observation_date,
    _render_turn,
    digest_system_prompt,
    parse_digest_xml,
)

FACTS_VERSION = "agent-report-facts-v1"
FACTS_FAMILY = "agent-report-facts"
# The fence keeps one bucket per family, so this share adds to the 10 percent of the agent-report
# family. The whole day cap still bounds every family together.
FACTS_SHARE_PCT = 5.0
ORIGIN_CLASS = "agent"
MAX_TOKENS = 2048
CALL_TIMEOUT_S = 30.0
# The digest parser scans to the end of the text for each unclosed tag, so its cost grows with
# length times tag count. A reply of 2048 tokens stays far below both bounds. A reply above either
# bound is refused before the parser runs.
MAX_REPLY_CHARS = 10_000
MAX_REPLY_TAGS = 200
MAX_FACTS = 20
MAX_PROCEDURES = 10
_LABEL = "MemoryAgentReportFacts"

Claims = tuple[list[dict[str, Any]], list[str]]


@dataclass(frozen=True, slots=True, kw_only=True)
class ReportFactsJob:
    """One committed report and the context the worker already resolved for it."""

    user_id: str
    project: str | None
    session_id: str
    report_id: int
    content: str
    ts: str
    subject_key: str
    consent: str
    pricing: dict[str, float]
    cap: float
    source_origins: frozenset[str | None]


def digest_claims(digest: dict[str, Any]) -> Claims:
    """Decisions, facts and procedures of one parsed digest, after the quality gate and the scrub.

    No count cap applies here. The caller bounds the number of claims.
    """
    gate_on = fact_quality_gate_enabled()
    facts = [
        {**fact, "text": text}
        for fact in (
            [
                {"text": decision, "type": "decision", "confidence": _DECISION_CONFIDENCE}
                for decision in digest.get("key_decisions") or []
            ]
            + list(digest.get("facts") or [])
        )
        if (text := scrub_derived_text(str(fact.get("text") or "")))
        and _keep_claim(text, gate_on=gate_on)
    ]
    procedures = [
        text
        for procedure in digest.get("procedures") or []
        if (text := scrub_derived_text(str(procedure or ""))) and _keep_claim(text, gate_on=gate_on)
    ]
    return facts, procedures


def parse_claims(reply: str, *, prompt: str) -> Claims:
    """Decisions, facts and procedures of one digest reply, after the structural quality gate.

    A reply that is too long, has too many tags or has no valid block yields no claims. The
    parser never raises.
    """
    if len(reply) > MAX_REPLY_CHARS or reply.count("<") > MAX_REPLY_TAGS:
        logger.debug(f"[{_LABEL}] reply refused before parsing: chars={len(reply)}")
        return [], []
    facts, procedures = digest_claims(parse_digest_xml(reply, prompt=prompt))
    return facts[:MAX_FACTS], procedures[:MAX_PROCEDURES]


@ineligible_when_refused
async def extract_report_facts(
    sm: async_sessionmaker[AsyncSession],
    job: ReportFactsJob,
    *,
    summarizer: ApiSummarizer,
    eligible: Callable[[], Awaitable[bool]],
    limiter: RateLimiter,
) -> str:
    """Extract and store typed rows for one report. Return a short status word.

    *eligible* repeats the worker gates and the consent check. The stage calls it before the
    paid call and again before the write. Every skip happens before any upstream call.
    """
    if not agent_report_facts_enabled():
        return "off"
    if job.project is None:
        return "no_project"
    if job.source_origins & MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES:
        return "untrusted_source"
    if not await eligible():
        return "ineligible"
    turn = {"ts": job.ts, "role": "assistant", "content": job.content}
    known_facts, shown = await gated(job, _known_facts_for_digest)(
        sm, user_id=job.user_id, turns=[turn], project=job.project, session_id=job.session_id
    )
    prompt = _digest_user_prompt(_render_turn(turn), _observation_date([turn]), known_facts)
    system = digest_system_prompt()
    reservation = max(
        MIN_COST_USD,
        (
            (len((system + prompt).encode("utf-8")) + 1024) * job.pricing["input"]
            + MAX_TOKENS * job.pricing["output"]
        )
        / 1_000_000,
    )
    await limiter.acquire()

    async def call() -> Claims | None:
        if not await eligible():
            return None
        async with asyncio.timeout(CALL_TIMEOUT_S):
            reply = await asyncio.create_task(
                summarizer.complete_single_attempt(
                    system, prompt, max_tokens=MAX_TOKENS, no_persist=True
                )
            )
        return parse_claims(reply, prompt=prompt)

    with spend_meter_scope():
        outcome = await guarded_attempt(
            sm,
            user_id=job.user_id,
            family=FACTS_FAMILY,
            subject_key=job.subject_key,
            max_attempts=1,
            request_prices_usd=[reservation],
            daily_cap_usd=job.cap,
            family_share_pct=FACTS_SHARE_PCT,
            candidate_count=1,
            call=call,
            session_id=job.session_id,
            project=job.project,
        )
    if outcome.status != "completed":
        return outcome.status
    if outcome.value is None:
        return "ineligible"
    facts, procedures = outcome.value
    if not facts and not procedures:
        return "empty"
    if not await eligible():
        return "ineligible"
    try:
        changed = await _store(sm, job, facts=facts, procedures=procedures, shown=shown)
    except (report_repository.RunChangedError, SourceErasedError):
        return "ineligible"
    logger.info(f"[{_LABEL}] report mined: kept={len(facts) + len(procedures)} changed={changed}")
    return "written"


async def _store(
    sm: async_sessionmaker[AsyncSession],
    job: ReportFactsJob,
    *,
    facts: list[dict[str, Any]],
    procedures: list[str],
    shown: list[Mapping[Any, Any]],
) -> int:
    """Plan both tiers with no transaction, then write them in one short transaction.

    The plans make the embedding calls and the adjudicator calls. The consent check takes the
    owner-row lock after both writes and just before the commit. A withdrawn consent rolls back.
    So does an erased report row or an erased row of *shown*, which raises ``SourceErasedError``.
    So does a refused request of the label hook, which raises ``MemoryGateDiscard``.
    """
    timeout_ms = int(_queue_settings()["consolidationStatementTimeoutMs"])
    plans = await gated(job, plan_tiers)(
        sm,
        facts=facts,
        procedures=procedures,
        user_id=job.user_id,
        event_ts=job.ts,
        project=job.project,
        origin_class=ORIGIN_CLASS,
        statement_timeout_ms=timeout_ms,
        hooks=_plan_hooks(),
    )
    async with sm() as session, session.begin():
        await _apply_worker_statement_timeout(session, timeout_ms)
        source_ids = [job.report_id]
        # The label hook of an extension can send the claims to a model from inside the apply.
        async with memory_send_scope(sm, job.user_id, job.project):
            changed = sum(
                [
                    await apply_ingest_plan(sm, plan, source_ids=source_ids, session=session)
                    for plan in plans
                ]
            )
        current = await report_repository.enrollment(
            session, user_id=job.user_id, project=job.project, lock=True
        )
        if current != job.consent:
            raise report_repository.RunChangedError()
        report = {
            "id": job.report_id,
            "ts": job.ts,
            "role": "agent_reported",
            "content": job.content,
            "project": job.project,
            "sessionId": job.session_id,
        }
        await require_sources(session, job.user_id, [report], shown=shown)
        await require_targets(session, job.user_id)
        return changed
