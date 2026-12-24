"""Opt-in mining of the raw assistant text of a finished subagent run for typed rows.

The agent report and the report facts stage work from a summary. This stage works from the
subagent's own assistant turns, which hold detail that a summary drops. It runs once for each run,
right after the worker commits the run's ``agent_reported`` row, and it is a pilot.

Gates, in this order. Every skip happens before any upstream call.

1. ``memorySubagentTurnFactsMode`` is not ``off``.
2. The run has a project.
3. No source turn has an untrusted origin.
4. The user is in ``memorySubagentTurnFactsUserIds``. An empty list means nobody.
5. The per-project enrollment consent still holds (``eligible``). The stage repeats the check before
   each paid call, and again inside the write transaction, which rolls back when the consent is gone.

The user list and the consent are both required. The list is the operator's choice of who takes
part in the pilot. The consent is memtrunk's own rule and the list never replaces it.

Arms. Mode ``shadow`` runs every report as the ``shadow`` arm. Mode ``on`` splits the reports by a
stable hash of the report id. ``memorySubagentTurnFactsOnSharePct`` percent run as the ``on`` arm and
the rest as the ``holdout`` arm. The ``on`` arm writes live rows through the shared dedup path. The
``shadow`` and ``holdout`` arms run the same dedup path as a plan and write the rows it would insert
as hidden rows instead (``isLatest = false``, see ``subagent_hidden_clause``). No reader shows a
hidden row. They exist so an operator can compare the arms. Every run leaves one counts-only row in
``subagent_turn_fact_run``, and the row holds no text.

Spend. The fence has one claim for the whole run, and the claim reserves the price of every planned
window. The family share of the fence limits the claim to ``memorySubagentTurnFactsSpendSharePct``
percent of the daily digest cap. The share covers only these window requests. The embedder and the
dedup adjudicator that the write path calls are outside it, and a shadow or holdout run still pays
the adjudicator, because it plans the same dedup as a live run. The ledger column ``costUsd`` holds
the reservation, which is also what the fence charges. Each window is one single-attempt request, because a retry inside
the call would send a request that the reservation does not cover. The fence is the done marker. It
allows one attempt, so a failed run is never repeated. A window that fails ends the run, and the
claims that earlier windows gave are still written. The single-attempt call reports a truncated reply
as an ordinary failure, so ``truncatedWindows`` stays 0.

Injection exposure. The extractor reads raw assistant text, which can repeat text that an attacker
placed in a web page or a tool result. In the ``on`` arm a claim of the model becomes a live row,
and a later recall can show it as memory. The structural claim gate and the secret scrub apply. No
screen for directives or injected instructions applies, so run mode ``shadow`` first and read the
hidden rows before you set mode ``on``. Mode ``on`` writes the procedural tier too.

Limits on the text. A turn keeps its first ``MAX_TURN_CHARS`` characters. A turn with more than
``MAX_TURN_GRAMMAR_TAGS`` opening grammar tags is dropped. A window closes at
``WINDOW_GRAMMAR_TAGS`` of them, and before a turn that would push its tags times its characters
over ``WINDOW_SCAN_BUDGET``. The parser is linear in the text. These bounds are a second guard that
keeps a window cheap if a parser loses that property. The stage starts no new window after
``MAX_SECONDS``, and each request stops at the time that is left of that cap.

The stage fails open. Nothing it does can fail, retry or remove the report.
"""

import asyncio
import hashlib
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import agent_report as report_repository
from ..repositories import attempt_fence, subagent_turn_fact_run
from ..repositories.erase_guard import SourceErasedError, require_sources
from ..repositories.restatement import require_targets
from ..repositories.session_memory import fetch_assistant_turns_by_ids, insert_memories
from ..shared.models import MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES
from ..shared.platform.logs import logger
from ..shared.platform.periodic import touch_heartbeat
from ..shared.runtime_config import (
    subagent_turn_facts_mode,
    subagent_turn_facts_on_share_pct,
    subagent_turn_facts_spend_share_pct,
    subagent_turn_facts_user_ids,
)
from ..shared.text_scrub import scrub_for_storage
from .agent_report_facts import ORIGIN_CLASS, Claims, digest_claims
from .attempt_guard import MIN_COST_USD, guarded_attempt
from .consolidation import (
    _apply_worker_statement_timeout,
    _known_facts_for_digest,
    _plan_hooks,
    _queue_settings,
)
from .consolidation_throttle import RateLimiter
from .ingest_apply import apply_ingest_plan
from .ingest_plan import plan_outcome, plan_tiers
from .spend_meter import spend_meter_scope
from .summarizer import (
    _TAG_ALTERNATION,
    ApiSummarizer,
    _digest_user_prompt,
    _forged_digest_values,
    _observation_date,
    _render_turn,
    digest_system_prompt,
    parse_digest_xml,
)

FAMILY: Final = "subagent-turn-facts"
VERSION: Final = "subagent-turn-facts-v1"
HEARTBEAT_LABEL: Final = "MemoryAgentReport"
ROW_EXTRA: Final = {"sessionKind": "subagent"}
WINDOW_TURNS: Final = 60
WINDOW_CHARS: Final = 100_000
MAX_WINDOWS: Final = 6
MAX_ITEMS: Final = 60
MAX_SECONDS: Final = 240.0
WINDOW_TIMEOUT_S: Final = 120.0
MAX_TOKENS: Final = 16_384
# A reply of MAX_TOKENS stays below both bounds. A reply above either bound is refused before the
# parser runs.
MAX_REPLY_CHARS: Final = 70_000
MAX_REPLY_TAGS: Final = 1_000
# The digest parser and the provenance check are linear in the text. Three bounds are a second
# guard. They keep a window cheap if a parser loses that property and scans to the end of the text
# for each grammar tag that is opened and never closed. A turn keeps at most MAX_TURN_CHARS
# characters. A turn that holds more than MAX_TURN_GRAMMAR_TAGS opening grammar tags is dropped.
# A window closes before a turn that would push its tags times its characters over
# WINDOW_SCAN_BUDGET, and it closes at WINDOW_GRAMMAR_TAGS tags. A quadratic scan costs about 2.6
# nanoseconds for each tag and character in each of the two passes (the stage and the parser). At
# the budget of 20 million that is 0.1 s for the window. A window of ordinary text never reaches a
# bound.
MAX_TURN_CHARS: Final = 65_536
MAX_TURN_GRAMMAR_TAGS: Final = 50
WINDOW_GRAMMAR_TAGS: Final = 200
WINDOW_SCAN_BUDGET: Final = 20_000_000
_GRAMMAR_OPEN_RE: Final = re.compile(
    rf"(?:<|&lt;|&#60;|&#x3c;)(?!/)(?:{_TAG_ALTERNATION})\b", re.IGNORECASE
)
_PROMPT_HASH_CHARS: Final = 12
# More than the longest secret form that needs its end to be found, such as a quoted value or a
# private key. The scrub reads this much behind the cut of a turn.
_SCRUB_MARGIN: Final = 8_192
_LABEL = "MemorySubagentTurnFacts"


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnFactsJob:
    """One finished subagent run with a committed report, and the context the worker resolved."""

    user_id: str
    project: str | None
    session_id: str
    agent_id: str
    report_id: int
    turn_ids: Sequence[int]
    ts: str
    consent: str
    model: str
    pricing: dict[str, float]
    cap: float
    source_origins: frozenset[str | None]


@dataclass(slots=True)
class Extraction:
    """What the paid part of one run did.

    *capped* is True when a cap (windows, items, wall clock) or a failed window cut the run short.
    *rejects* counts the claims that the forged-tag filter and the quality gate removed.
    """

    facts: list[dict[str, Any]] = field(default_factory=list)
    procedures: list[str] = field(default_factory=list)
    windows: int = 0
    input_chars: int = 0
    rejects: int = 0
    capped: bool = False
    failed: bool = False
    ineligible: bool = False


def _scrubbed_start(text: str) -> str:
    """The first ``MAX_TURN_CHARS`` characters of the storage scrub of *text*. A turn can hold a
    megabyte, so the scrub reads ``_SCRUB_MARGIN`` characters behind the cut and no more."""
    if len(text) <= (read := MAX_TURN_CHARS + _SCRUB_MARGIN):
        return scrub_for_storage(text)[:MAX_TURN_CHARS]
    scrubbed = scrub_for_storage(text[:read])
    # The read can end inside a secret, and redactions can move that part in front of the cut.
    return scrubbed[: min(MAX_TURN_CHARS, max(len(scrubbed) - _SCRUB_MARGIN, 0))]


def assistant_text_turns(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The assistant rows with non-blank text, in order, with the credentials scrubbed from the text.

    A turn keeps its first ``MAX_TURN_CHARS`` characters, because a stored turn can hold a megabyte
    and the cost of a window grows with its characters. The storage scrub runs before this cut, so
    the cut leaves no part of a secret visible. The scrub reads a bounded start of the turn, so a
    turn with many secrets can keep fewer characters. A row that then holds more than
    ``MAX_TURN_GRAMMAR_TAGS`` opening grammar tags is dropped. It is either an attack on the parser
    or text that no digest can use. Each kept turn carries its count of opening grammar tags in
    ``grammarTags``, which ``make_windows`` reads.
    """
    turns: list[dict[str, Any]] = []
    for row in rows:
        if row.get("role") != "assistant" or not str(row.get("content") or "").strip():
            continue
        content = _scrubbed_start(str(row["content"]))
        if (tags := len(_GRAMMAR_OPEN_RE.findall(content))) > MAX_TURN_GRAMMAR_TAGS:
            logger.debug(f"[{_LABEL}] turn dropped: {tags} opening grammar tags")
            continue
        turns.append({**row, "content": content, "grammarTags": tags})
    return turns


def make_windows(turns: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Cut *turns* in order into windows.

    A window closes at the turn that reaches 60 turns, 100,000 characters or ``WINDOW_GRAMMAR_TAGS``
    opening grammar tags, and keeps that turn. A window also closes before a turn that would push
    the product of its tags and its characters over ``WINDOW_SCAN_BUDGET``. A single turn is
    always inside the budget, because a turn holds at most 50 tags and ``MAX_TURN_CHARS``
    characters.
    """
    windows: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = tags = 0
    for turn in turns:
        turn_size = len(str(turn.get("content") or ""))
        turn_tags = int(turn.get("grammarTags") or 0)
        if current and (tags + turn_tags) * (size + turn_size) > WINDOW_SCAN_BUDGET:
            windows.append(current)
            current, size, tags = [], 0, 0
        current.append(turn)
        size += turn_size
        tags += turn_tags
        if len(current) >= WINDOW_TURNS or size >= WINDOW_CHARS or tags >= WINDOW_GRAMMAR_TAGS:
            windows.append(current)
            current, size, tags = [], 0, 0
    return [*windows, current] if current else windows


def arm_for(report_id: int | str, mode: str, on_share_pct: int) -> str:
    """``shadow``, ``on`` or ``holdout`` for one report. Pure and stable for a report id."""
    if mode == "shadow":
        return "shadow"
    bucket = int.from_bytes(hashlib.sha256(str(report_id).encode()).digest(), "big") % 100
    return "on" if bucket < on_share_pct else "holdout"


def _without_forged(digest: dict[str, Any], window: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The digest minus every claim that a grammar tag in the window's own text delimited.

    The provenance check inside ``parse_digest_xml`` measures the whole prompt. When the
    ``<known_facts>`` block is present, its rule text holds a literal ``<fact>`` and
    ``<procedure>``. They pair with a forged closing tag in a turn and hide the forged value. This
    pass measures the transcript alone with the same shipped function. Both sides compare in
    the form of ``_normalised``, so a forged value that spans two lines matches a reply that
    joins them.
    """
    forged = {
        _normalised(value)
        for value in _forged_digest_values("\n".join(_render_turn(turn) for turn in window))
    }

    def kept(text: Any) -> bool:
        return _normalised(str(text or "")) not in forged

    return {
        **digest,
        "key_decisions": [item for item in digest.get("key_decisions") or [] if kept(item)],
        "facts": [item for item in digest.get("facts") or [] if kept(item.get("text"))],
        "procedures": [item for item in digest.get("procedures") or [] if kept(item)],
    }


def _normalised(text: str) -> str:
    return " ".join(text.lower().split())


def _merge(
    kept: list[Any],
    seen: set[str],
    claims: Sequence[Any],
    *,
    text_of: Callable[[Any], str],
    room: int,
) -> bool:
    """Append the claims not seen yet, up to *room*. True when the cap dropped one."""
    for claim in claims:
        if (key := _normalised(text_of(claim))) in seen:
            continue
        if room <= 0:
            return True
        seen.add(key)
        kept.append(claim)
        room -= 1
    return False


def _prompt_hash(system: str) -> str:
    return hashlib.sha256(system.encode()).hexdigest()[:_PROMPT_HASH_CHARS]


def _window_price(system: str, prompt: str, pricing: dict[str, float]) -> float:
    return max(
        MIN_COST_USD,
        (
            (len((system + prompt).encode("utf-8")) + 1024) * pricing["input"]
            + MAX_TOKENS * pricing["output"]
        )
        / 1_000_000,
    )


def _window_claims(reply: str, window: Sequence[dict[str, Any]], prompt: str) -> tuple[Claims, int]:
    """The kept claims of one reply and the number of claims that the filters removed."""
    if len(reply) > MAX_REPLY_CHARS or reply.count("<") > MAX_REPLY_TAGS:
        logger.debug(f"[{_LABEL}] reply refused before parsing: chars={len(reply)}")
        return ([], []), 0
    parsed = parse_digest_xml(reply, prompt=prompt)
    facts, procedures = digest_claims(_without_forged(parsed, window))
    seen = (
        len(parsed.get("key_decisions") or [])
        + len(parsed.get("facts") or [])
        + len(parsed.get("procedures") or [])
    )
    return (facts, procedures), seen - len(facts) - len(procedures)


async def _run_windows(
    summarizer: ApiSummarizer,
    *,
    system: str,
    windows: Sequence[Sequence[dict[str, Any]]],
    prompts: Sequence[str],
    eligible: Callable[[], Awaitable[bool]],
    limiter: RateLimiter,
    clock: Callable[[], float],
) -> Extraction:
    """Send one single-attempt request for each window, until a cap or a failure stops the run."""
    out = Extraction()
    seen_facts: set[str] = set()
    seen_procedures: set[str] = set()
    started = clock()
    for window, prompt in zip(windows, prompts, strict=True):
        if clock() - started >= MAX_SECONDS or len(out.facts) + len(out.procedures) >= MAX_ITEMS:
            out.capped = True
            break
        if not await eligible():
            out.ineligible = True
            break
        await limiter.acquire()
        out.windows += 1
        out.input_chars += sum(len(str(turn["content"])) for turn in window)
        try:
            async with asyncio.timeout(min(WINDOW_TIMEOUT_S, MAX_SECONDS - (clock() - started))):
                reply = await asyncio.create_task(
                    summarizer.complete_single_attempt(
                        system, prompt, max_tokens=MAX_TOKENS, no_persist=True
                    )
                )
        except Exception as exc:  # noqa: BLE001 — a failed window ends the run, never the report
            logger.warn(f"[{_LABEL}] window failed: {type(exc).__name__}")
            out.failed = out.capped = True
            break
        finally:
            touch_heartbeat(HEARTBEAT_LABEL)
        (facts, procedures), rejected = _window_claims(reply, window, prompt)
        out.rejects += rejected
        room = MAX_ITEMS - len(out.facts) - len(out.procedures)
        out.capped |= _merge(
            out.facts, seen_facts, facts, text_of=lambda claim: str(claim["text"]), room=room
        )
        room = MAX_ITEMS - len(out.facts) - len(out.procedures)
        out.capped |= _merge(out.procedures, seen_procedures, procedures, text_of=str, room=room)
    return out


def _ledger_row(
    job: TurnFactsJob, *, mode: str, arm: str, status: str, prompt_hash: str, **counts: Any
) -> dict[str, Any]:
    return {
        "userId": job.user_id,
        "reportId": job.report_id,
        "mode": mode,
        "arm": arm,
        "model": job.model,
        "promptHash": prompt_hash,
        "status": status,
        **counts,
    }


class _MarkerTaken(Exception):
    """Another run holds the ledger marker of this report and mode, so this write must roll back."""


async def _write(
    sm: async_sessionmaker[AsyncSession],
    job: TurnFactsJob,
    out: Extraction,
    *,
    mode: str,
    arm: str,
    prompt_hash: str,
    cost_usd: float,
    shown: list[Mapping[Any, Any]],
) -> bool:
    """Plan both tiers with no transaction, then write the claims and the ledger row in one short
    transaction.

    The plans make the embedding calls and the adjudicator calls. The ``on`` arm applies them, so
    its procedural plan sees the outcome of its fact plan. A hidden arm applies nothing and plans
    both tiers against the same stored rows.

    The ledger row goes last, with the counts of the plans. A unique-key conflict means another
    run holds the marker, so the transaction rolls back and this returns False. The consent check
    takes the owner-row lock after the writes and just before the commit. A withdrawn consent
    rolls back everything, ledger row included. So does an erased report row or an erased row of
    *shown*.
    """
    timeout_ms = int(_queue_settings()["consolidationStatementTimeoutMs"])
    plans = await plan_tiers(
        sm,
        facts=out.facts,
        procedures=out.procedures,
        chain=arm == "on",
        user_id=job.user_id,
        event_ts=job.ts,
        project=job.project,
        origin_class=ORIGIN_CLASS,
        row_extra=ROW_EXTRA,
        statement_timeout_ms=timeout_ms,
        hooks=_plan_hooks(),
    )
    source_ids = [job.report_id]
    try:
        async with sm() as session, session.begin():
            await _apply_worker_statement_timeout(session, timeout_ms)
            if arm == "on":
                for plan in plans:
                    await apply_ingest_plan(sm, plan, source_ids=source_ids, session=session)
            outcomes = [plan_outcome(plan) for plan in plans]
            if arm != "on" and (rows := [row for outcome in outcomes for row in outcome.rows]):
                await insert_memories(
                    session,
                    [
                        {**row, "sourceIds": source_ids, "isLatest": False, "concepts": []}
                        for row in rows
                    ],
                    current_model=next((plan.model for plan in plans if plan.model), None),
                )
            if not await subagent_turn_fact_run.insert_run(
                session,
                _ledger_row(
                    job,
                    mode=mode,
                    arm=arm,
                    status="ok" if out.facts or out.procedures else "no_items",
                    prompt_hash=prompt_hash,
                    inputChars=out.input_chars,
                    windows=out.windows,
                    items=len(out.facts) + len(out.procedures),
                    rejects=out.rejects,
                    folded=sum(outcome.folded for outcome in outcomes),
                    newRows=sum(len(outcome.rows) for outcome in outcomes),
                    wouldSupersede=sum(outcome.would_supersede for outcome in outcomes),
                    costUsd=cost_usd,
                ),
            ):
                raise _MarkerTaken
            current = await report_repository.enrollment(
                session, user_id=job.user_id, project=job.project, lock=True
            )
            if current != job.consent:
                raise report_repository.RunChangedError()
            report = {
                "id": job.report_id,
                "ts": job.ts,
                "role": "agent_reported",
                "project": job.project,
                "sessionId": job.session_id,
            }
            await require_sources(session, job.user_id, [report], shown=shown)
            await require_targets(session, job.user_id)
    except _MarkerTaken:
        return False
    return True


async def _record_skipped(
    job: TurnFactsJob, sm: async_sessionmaker[AsyncSession], **row: Any
) -> None:
    async with sm() as session, session.begin():
        await subagent_turn_fact_run.insert_run(session, _ledger_row(job, status="skipped", **row))


async def run_subagent_turn_facts(
    sm: async_sessionmaker[AsyncSession],
    job: TurnFactsJob,
    *,
    summarizer: ApiSummarizer,
    eligible: Callable[[], Awaitable[bool]],
    limiter: RateLimiter,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """Mine one finished subagent run and return a short status word.

    The status is ``off``, ``no_project``, ``untrusted_source``, ``not_allowed``, ``ineligible``,
    ``no_spend_share``, ``done``, ``no_turns``, ``failed``, ``no_items`` or ``written``. A fence
    refusal returns the status of the fence. *eligible* repeats the worker gates and the consent
    check. The ``clock`` argument exists for the wall-clock cap.
    """
    if (mode := subagent_turn_facts_mode()) == "off":
        return "off"
    if job.project is None:
        return "no_project"
    if job.source_origins & MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES:
        return "untrusted_source"
    if job.user_id not in subagent_turn_facts_user_ids():
        return "not_allowed"
    if not await eligible():
        return "ineligible"
    if not (share := subagent_turn_facts_spend_share_pct()):
        return "no_spend_share"
    arm = arm_for(job.report_id, mode, subagent_turn_facts_on_share_pct())
    system = digest_system_prompt()
    prompt_hash = _prompt_hash(system)
    async with sm() as session:
        if await subagent_turn_fact_run.run_exists(session, job.user_id, job.report_id, mode):
            return "done"
        rows = await fetch_assistant_turns_by_ids(
            session, user_id=job.user_id, ids=list(job.turn_ids)
        )
    if not (turns := assistant_text_turns(rows)):
        await _record_skipped(job, sm, mode=mode, arm=arm, prompt_hash=prompt_hash)
        return "no_turns"
    windows = make_windows(turns)[:MAX_WINDOWS]
    known_facts, shown = await _known_facts_for_digest(
        sm, user_id=job.user_id, turns=windows[0], project=job.project, session_id=job.session_id
    )
    prompts = [
        _digest_user_prompt(
            "\n".join(_render_turn(turn) for turn in window), _observation_date(window), known_facts
        )
        for window in windows
    ]
    prices = [_window_price(system, prompt, job.pricing) for prompt in prompts]

    async def call() -> Extraction:
        return await _run_windows(
            summarizer,
            system=system,
            windows=windows,
            prompts=prompts,
            eligible=eligible,
            limiter=limiter,
            clock=clock,
        )

    with spend_meter_scope():
        outcome = await guarded_attempt(
            sm,
            user_id=job.user_id,
            family=FAMILY,
            subject_key=attempt_fence.subject_key(
                VERSION, job.session_id, job.agent_id, job.project
            ),
            max_attempts=1,
            request_prices_usd=prices,
            daily_cap_usd=job.cap,
            family_share_pct=float(share),
            candidate_count=len(prices),
            call=call,
            session_id=job.session_id,
            project=job.project,
        )
    if outcome.status != "completed":
        return outcome.status
    if (out := outcome.value) is None or out.ineligible:
        return "ineligible"
    if out.failed and not (out.facts or out.procedures):
        return "failed"
    if not await eligible():
        return "ineligible"
    try:
        written = await _write(
            sm,
            job,
            out,
            mode=mode,
            arm=arm,
            prompt_hash=prompt_hash,
            cost_usd=sum(prices),
            shown=shown,
        )
    except (report_repository.RunChangedError, SourceErasedError):
        return "ineligible"
    if not written:
        return "done"
    logger.info(
        f"[{_LABEL}] run mined: arm={arm} windows={out.windows} "
        f"items={len(out.facts) + len(out.procedures)} rejects={out.rejects}"
    )
    return "written" if out.facts or out.procedures else "no_items"
