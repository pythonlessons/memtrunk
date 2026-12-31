"""Mine the subagent turn facts of runs that the stage never saw, with a dry run and an approval hash.

A run that was reported before the stage existed, or while the stage was off, has no run row for the
current mode. This command finds those runs for the users on the stage allowlist and calls the stage
for each one in turn. The stage keeps its own gates, its fence and its run row, so a live worker and
this command never mine the same run twice.

The dry run prints counts, skip reasons and an estimate. It makes no model call. With ``--approve``
set to the plan hash, the command spends real money, one run at a time, behind one shared rate
limiter. The output holds user ids, report ids and counts, never row text.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Final

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import agent_report as repository
from ..repositories import subagent_turn_fact_run, summarizer_config
from ..repositories.agent_report import ReportedRun
from ..shared import gateway_policy, knob_store
from ..shared.models import MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES
from ..shared.runtime_config import (
    subagent_turn_facts_mode,
    subagent_turn_facts_spend_share_pct,
    subagent_turn_facts_user_ids,
)
from .agent_report import _Candidate, _gates, _resolve_candidate, effective_daily_digest_cap_usd
from .consolidation_throttle import RateLimiter
from .subagent_turn_facts import TurnFactsJob, run_subagent_turn_facts
from .summarizer import ApiSummarizer

PLAN_VERSION: Final = 1
PILOT_USD_PER_RUN: Final = 0.0048
MIN_LEDGER_ROWS: Final = 20
MAX_RPM: Final = 5
MAX_CONSECUTIVE_FAILURES: Final = 3
_REPORT_PAGE: Final = 500
_MINED: Final = frozenset({"written", "no_items"})
_FAILED: Final = frozenset({"failed", "unknown"})
_STOPS_USER: Final = frozenset({"over_budget", "no_spend_share", "not_allowed"})


class BackfillError(Exception):
    """The backfill refuses to run. The message holds no row text and no secret."""


@dataclass(slots=True)
class _UserPlan:
    user_id: str
    per_run_usd: float = PILOT_USD_PER_RUN
    basis: str = "pilot"
    reports: int = 0
    with_ledger: int = 0
    skipped: Counter[str] = field(default_factory=Counter)
    runs: list[ReportedRun] = field(default_factory=list)

    @property
    def estimated_usd(self) -> float:
        return len(self.runs) * self.per_run_usd


@dataclass(frozen=True, slots=True)
class _Plan:
    mode: str
    entries: list[_UserPlan]
    share_usd: float
    plan_hash: str


@dataclass(frozen=True, slots=True)
class _Prepared:
    reason: str | None = None
    job: TurnFactsJob | None = None
    candidate: _Candidate | None = None


async def warm_caches() -> None:
    """Load the knob and the gateway policy caches. A cold cache reads as every gate closed."""
    await knob_store.reload()
    await gateway_policy.reload()
    if not knob_store.knobs_loaded():
        raise BackfillError("the memory knobs could not be read, so every gate reads as closed")


async def _report_pages(
    sm: async_sessionmaker[AsyncSession], user_id: str
) -> AsyncIterator[list[ReportedRun]]:
    after = 0
    while True:
        async with sm() as session:
            page = await repository.reported_runs_page(
                session, user_id=user_id, after_id=after, limit=_REPORT_PAGE
            )
        if not page:
            return
        yield page
        after = page[-1].report_id


async def _prepare(
    sm: async_sessionmaker[AsyncSession],
    user_id: str,
    run: ReportedRun,
    candidates: dict[str, _Candidate | None],
) -> _Prepared:
    """Decide whether the stage may mine *run* now. The job is built only when it may.

    The checks follow the report worker, in the order of their cost. The stage repeats the
    allowlist and the fence checks, so this function never decides those.
    """
    if run.project is None:
        return _Prepared("no_project")
    if not _gates():
        return _Prepared("gates_closed")
    async with sm() as session:
        consent = await repository.enrollment(session, user_id=user_id, project=run.project)
    if not consent:
        return _Prepared("no_consent")
    if run.ts < consent or run.consent_at < consent:
        return _Prepared("pre_consent")
    if user_id not in candidates:
        candidates[user_id] = await _resolve_candidate(sm, user_id)
    if (candidate := candidates[user_id]) is None:
        return _Prepared("no_candidate")
    if not math.isfinite(cap := effective_daily_digest_cap_usd()) or cap <= 0:
        return _Prepared("no_cap")
    async with sm() as session:
        turns = await repository.source_turns(session, user_id=user_id, run=run, consent=consent)
    if turns is None:
        return _Prepared("pre_consent")
    if not any(turn["role"] == "assistant" for turn in turns):
        return _Prepared("no_source_turns")
    origins = frozenset(turn["originClass"] for turn in turns)
    if origins & MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES:
        return _Prepared("untrusted_source")
    job = TurnFactsJob(
        user_id=user_id,
        project=run.project,
        session_id=run.session_id,
        agent_id=run.agent_id,
        report_id=run.report_id,
        turn_ids=run.source_ids,
        ts=run.ts,
        consent=consent,
        model=candidate.model,
        pricing=candidate.pricing,
        cap=cap,
        source_origins=origins,
    )
    return _Prepared(job=job, candidate=candidate)


async def _scan_user(
    sm: async_sessionmaker[AsyncSession],
    user_id: str,
    mode: str,
    candidates: dict[str, _Candidate | None],
    *,
    room: int | None,
) -> _UserPlan:
    """Count the reports of one user and collect the runs to mine, at most *room* of them."""
    entry = _UserPlan(user_id)
    async with sm() as session:
        done = await subagent_turn_fact_run.report_ids_for_mode(session, user_id, mode)
        count, average = await subagent_turn_fact_run.cost_stats(session, user_id, mode)
    if count >= MIN_LEDGER_ROWS:
        entry.per_run_usd, entry.basis = average, "ledger"
    async for page in _report_pages(sm, user_id):
        for run in page:
            entry.reports += 1
            if run.report_id in done:
                entry.with_ledger += 1
                continue
            if reason := (await _prepare(sm, user_id, run, candidates)).reason:
                entry.skipped[reason] += 1
                continue
            entry.runs.append(run)
            if len(entry.runs) == room:
                return entry
    return entry


def _plan_hash(
    mode: str,
    users: list[str] | None,
    max_runs: int | None,
    share_usd: float,
    entries: Sequence[_UserPlan],
) -> str:
    body = {
        "version": PLAN_VERSION,
        "mode": mode,
        "filters": {"users": users, "maxRuns": max_runs},
        "dailyShareUsd": round(share_usd, 6),
        "users": [
            {
                "userId": e.user_id,
                "reports": e.reports,
                "withLedger": e.with_ledger,
                "eligible": len(e.runs),
                "skipped": dict(sorted(e.skipped.items())),
                "estimatedUsd": round(e.estimated_usd, 6),
                "runsSha256": hashlib.sha256(
                    ",".join(str(run.report_id) for run in e.runs).encode()
                ).hexdigest(),
            }
            for e in entries
        ],
    }
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


async def make_plan(
    sm: async_sessionmaker[AsyncSession],
    users: Sequence[str] | None = None,
    *,
    max_runs: int | None = None,
) -> _Plan:
    """Collect the runs to mine for each allowlisted user. Makes no model call and writes nothing.

    With *max_runs* set, the plan stops once it holds that many runs, so the estimate and the
    hash describe exactly the runs that an approval would mine.
    """
    mode = subagent_turn_facts_mode()
    chosen = sorted(set(users)) if users else None
    allowed = subagent_turn_facts_user_ids()
    scope = [] if mode == "off" else sorted(allowed.intersection(chosen) if chosen else allowed)
    candidates: dict[str, _Candidate | None] = {}
    entries: list[_UserPlan] = []
    room = max_runs
    for user_id in scope:
        entries.append(entry := await _scan_user(sm, user_id, mode, candidates, room=room))
        if room is not None:
            room -= len(entry.runs)
            if room == 0:
                break
    share_usd = effective_daily_digest_cap_usd() * subagent_turn_facts_spend_share_pct() / 100
    return _Plan(mode, entries, share_usd, _plan_hash(mode, chosen, max_runs, share_usd, entries))


def render_plan(plan: _Plan) -> str:
    lines = [
        f"{e.user_id} reports={e.reports} with_ledger={e.with_ledger} eligible={len(e.runs)} "
        f"estimated_usd={e.estimated_usd:.4f} basis={e.basis} "
        f"skipped[{','.join(f'{reason}={n}' for reason, n in sorted(e.skipped.items()))}]"
        for e in plan.entries
    ]
    lines += [
        "",
        f"mode={plan.mode} users={len(plan.entries)} "
        f"eligible={sum(len(e.runs) for e in plan.entries)} "
        f"estimated_usd={sum(e.estimated_usd for e in plan.entries):.4f} "
        f"daily_share_usd_per_user={plan.share_usd:.4f}",
        f"backfill_hash={plan.plan_hash}",
    ]
    if plan.mode == "off":
        lines.append("memorySubagentTurnFactsMode is off, so the plan is empty.")
    return "\n".join(lines)


def _eligibility(
    sm: async_sessionmaker[AsyncSession], job: TurnFactsJob, candidate: _Candidate
) -> Callable[[], Awaitable[bool]]:
    """The check that the stage repeats before each model call: gates, summarizer and consent."""

    async def eligible() -> bool:
        if not _gates():
            return False
        async with sm() as session:
            chain = await summarizer_config.get_chain_raw(session, job.user_id, "digest")
            if not chain or chain[0] != candidate.cfg:
                return False
            return (
                await repository.enrollment(session, user_id=job.user_id, project=job.project)
                == job.consent
            )

    return eligible


@dataclass(slots=True)
class _Totals:
    mined: int = 0
    failed: int = 0
    skipped: int = 0
    spent_usd: float = 0.0


async def _mine(sm: async_sessionmaker[AsyncSession], plan: _Plan) -> _Totals:
    limiter = RateLimiter(max_rpm=MAX_RPM)
    candidates: dict[str, _Candidate | None] = {}
    totals = _Totals()
    stopped: set[str] = set()
    streak = 0
    for entry in plan.entries:
        for run in entry.runs:
            if entry.user_id in stopped:
                totals.skipped += 1
                continue
            prepared = await _prepare(sm, entry.user_id, run, candidates)
            if (job := prepared.job) is None or (candidate := prepared.candidate) is None:
                totals.skipped += 1
                continue
            summarizer = ApiSummarizer(
                base_url=candidate.base,
                api_key=candidate.key,
                model=candidate.model,
                protocol=candidate.provider,
            )
            try:
                status = await run_subagent_turn_facts(
                    sm,
                    job,
                    summarizer=summarizer,
                    eligible=_eligibility(sm, job, candidate),
                    limiter=limiter,
                )
            except Exception as exc:  # noqa: BLE001  one failed run must not end the others
                status = f"error:{type(exc).__name__}"
            print(f"{entry.user_id} {run.report_id} {status}")
            if status == "off":
                print("stop run reason=the stage is off")
                return totals
            if status in _MINED:
                totals.mined += 1
                totals.spent_usd += entry.per_run_usd
                streak = 0
            elif status in _FAILED or status.startswith("error:"):
                totals.failed += 1
                if (streak := streak + 1) >= MAX_CONSECUTIVE_FAILURES:
                    print(f"stop run reason={streak} failures in a row")
                    return totals
            else:
                totals.skipped += 1
            if status in _STOPS_USER:
                stopped.add(entry.user_id)
                print(f"stop user={entry.user_id} reason={status}")
    return totals


async def run_backfill(
    sm: async_sessionmaker[AsyncSession],
    *,
    users: Sequence[str] | None,
    max_runs: int | None,
    approve: str | None,
) -> None:
    """Print the plan. With *approve* equal to the plan hash, mine the runs and print the totals."""
    plan = await make_plan(sm, users, max_runs=max_runs)
    print(render_plan(plan))
    if approve is None:
        print("dry run only: add --approve HASH to mine these runs, which spends real money")
        return
    if approve != plan.plan_hash:
        raise BackfillError(
            "approved hash does not equal the live plan hash, run the dry run again"
        )
    if plan.mode == "off":
        raise BackfillError("memorySubagentTurnFactsMode is off, set it to shadow or on first")
    totals = await _mine(sm, plan)
    print(
        f"mined={totals.mined} failed={totals.failed} skipped={totals.skipped} "
        f"spent_estimate_usd={totals.spent_usd:.4f}"
    )
