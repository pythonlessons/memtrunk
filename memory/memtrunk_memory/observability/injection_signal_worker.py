"""Outcome-learning scorer: drains unscored MemoryInjectionEvent rows, joins each to
its assistant reply, and persists per-memory attribution plus cumulative outcome
labels.

Sole caller of the pure per-memory attribution detector in
injection_signals.py and the sole writer of MemoryInjectionSignal rows; also the sole
writer of MemoryLabelStat rows outside the project-delete cleanup path
(memory/repositories/label_stat.py::delete_memory_labels_for_project). Runs on the
MEMORY pool like the gateway's sibling memory_injection_event sweeper, whose
scaffold — module-level asyncio.Task, fixed-key non-blocking Postgres advisory lock,
chunked per-batch commit — this module mirrors exactly.

Scoring one event never fails partially: signalsAt (the idempotence watermark) is
stamped together with whatever signal/label rows the join produced, in the SAME
per-batch commit, so a crash mid-tick can only ever leave an event in its ORIGINAL
unscored state — never a half-scored one a retry would double-count.

A batch can run long enough to outlive the watchdog's stale window (a full
memoryInjectionSignalBatchSize worth of joins, detector calls and label upserts), so
— unlike the sweeper, whose single delete per tick is fast enough not to need it —
this worker calls touch_heartbeat once per completed batch.

A first cut of this module also shipped rejection detection (a rejectedShared label
plus a rejectionMode scope), but it was cut entirely because it failed its own
pre-registered false-positive bar — dropped rather than shipped as an unvalidated signal, as its
pre-registered fallback required.

Outcome instrument v2 is a second, opt-in scoring path for events recorded with
``scorerVersion`` 2. It scores each rendered memory against the prefix the model was actually
shown (``renderedChars``) rather than the row's current full content, joins the reply by the
composite (owner, session, correlation) key rather than correlation alone, aggregates the
correlated assistant turns and — while the replay ledger is on — walks forward over a few
later turns of the same owner's session when the correlated reply is thin, and scores every
rendered row against a same-user, different-session placebo reply for a chance baseline. Its
labels live in separate ".v2" scopes and the event is held until its walk window has matured.
Legacy events (NULL scorerVersion) take the unchanged v1 path below; nothing here rescores
stamped history.

Every outcome label is "attributed", "neutral" or "unscored", keyed off the detector's
method rather than its bare boolean (see _outcome_label). Folding METHOD_NO_CONTENT and
METHOD_TOO_SHORT — "the detector could not look at this row at all" — into "neutral"
understates attributionRate, since label_stat._row_breakdown's rate divides by the sum of
both; label_aggregate now excludes "unscored" from that denominator and reports it
separately via scoredShare.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Final, NamedTuple

from sqlalchemy import and_, func, or_, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.platform.engine import get_memory_sessionmaker
from ..shared.models import MemoryCaptureTurn, MemoryInjectionEvent, SessionMemory
from ..shared.platform.locks import try_advisory_lock
from ..repositories.injection_event import (
    SCORER_VERSION_V2,
    select_next_event_ts,
    select_unscored,
    write_signals,
)
from ..shared.platform.logs import logger, safe_exc_text
from ..shared.platform.periodic import (
    run_periodic,
    start_periodic,
    stop_periodic,
    touch_heartbeat,
)
from ..shared.platform.clock import now_iso
from ..repositories.label_stat import PAIRED_TIER_SCOPE, PLACEBO_TIER_SCOPE, record_labels
from ..repositories.session_memory import not_subagent_hidden
from ..shared.ledger_gate import memory_ledger_enabled
from ..shared.render_text import rendered_row_content, unescape_forged_tags
from ..shared.runtime_config import get_settings, int_setting
from .injection_signals import (
    METHOD_NGRAM,
    METHOD_NO_CONTENT,
    METHOD_NONE,
    METHOD_TOKEN,
    METHOD_TOO_SHORT,
    clean_reply_length,
    detect_attribution,
    is_walk_trigger_reply,
)

_task: asyncio.Task[None] | None = None
_LABEL = "MemoryInjectionSignalWorker"

# Fixed (not per-email) advisory-lock key: this worker scores once per tick for the
# whole table, unlike the host application's per-account lock.
_ADVISORY_LOCK_KEY = int.from_bytes(
    hashlib.blake2b(b"memory_injection_signal_scan", digest_size=8).digest(), "big", signed=True
)

_AGE_BUCKET_CEILINGS = ((1, "0-1d"), (7, "1-7d"), (30, "7-30d"), (90, "30-90d"))

# Adaptive batch-size + quarantine state, in-process only (never persisted, never
# shared across deploy colors -- each color degrades and regrows independently).
# _adaptive_batch_size is None until the first tick seeds it from the configured
# ceiling; _isolated_failure_ticks tracks, per event id, how many DISTINCT ticks it
# has now failed while attempted ALONE (signal 1 of quarantine's two-signal gate).
_adaptive_batch_size: int | None = None
_consecutive_clean_batches = 0
_CLEAN_STREAK_TO_REGROW = 3  # undegraded batches in a row before doubling toward the ceiling
_isolated_failure_ticks: dict[int, int] = {}


_LABEL_ATTRIBUTED = "attributed"
_LABEL_NEUTRAL = "neutral"
_LABEL_UNSCORED = "unscored"

# The detector's method, not its bare boolean, decides the label: METHOD_NO_CONTENT and
# METHOD_TOO_SHORT both mean "the detector could not look at this row at all", never
# evidence the memory went unused — folding either into _LABEL_NEUTRAL (the prior
# behavior) put unmeasurable rows in the denominator of every rate the label store feeds.
_LABEL_BY_METHOD = {
    METHOD_TOKEN: _LABEL_ATTRIBUTED,
    METHOD_NGRAM: _LABEL_ATTRIBUTED,
    METHOD_NONE: _LABEL_NEUTRAL,
}


def _outcome_label(method: str) -> str:
    """The cumulative outcome label for one rendered row's detector *method*.

    An unmapped method falls to "unscored", never "neutral": a value this mapping has not
    seen is by construction one the detector could not score, and folding it into "neutral"
    is the exact defect this mapping exists to fix.
    """
    if method in (METHOD_NO_CONTENT, METHOD_TOO_SHORT):
        return _LABEL_UNSCORED
    return _LABEL_BY_METHOD.get(method, _LABEL_UNSCORED)


def _parse_iso(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _age_bucket(event_ts: str, memory_ts: str) -> str:
    """Bucket a rendered memory's age AT INJECTION TIME — event_ts minus memory_ts,
    never "now": scoring can lag injection by an arbitrary backlog depth, and a
    bucket computed at scoring time would drift the same memory into a later bucket
    purely as a function of how long it sat in the queue.
    """
    event_dt = _parse_iso(event_ts)
    memory_dt = _parse_iso(memory_ts)
    if event_dt is None or memory_dt is None:
        return "unknown"
    age_days = (event_dt - memory_dt).total_seconds() / 86400
    if age_days < 0:
        return "unknown"
    for ceiling, label in _AGE_BUCKET_CEILINGS:
        if age_days <= ceiling:
            return label
    return "90d+"


async def _find_assistant_reply(session: AsyncSession, event: MemoryInjectionEvent) -> str | None:
    """The earliest assistant-role turn sharing *event*'s userId and correlationId,
    or None on a join miss (no correlationId, or no matching inbox row yet).

    event.correlationId is checked for None in Python BEFORE the query is built:
    SQLAlchemy compiles ``Column == None`` to ``IS NULL``, which would wrongly match
    every OTHER NULL-correlationId inbox row instead of correctly finding
    nothing for an event that never had one.
    """
    if event.correlationId is None:
        return None
    return await session.scalar(
        select(MemoryCaptureTurn.content)
        .where(
            MemoryCaptureTurn.correlationId == event.correlationId,
            MemoryCaptureTurn.userId == event.userId,
            MemoryCaptureTurn.role == "assistant",
        )
        .order_by(MemoryCaptureTurn.ts)
        .limit(1)
    )


async def _score_rendered_rows(
    session: AsyncSession, event: MemoryInjectionEvent, assistant_text: str
) -> tuple[list[tuple[int, bool, str]], list[tuple[str, str | None, str]]]:
    """Score every rendered id against *assistant_text*, returning (signals, labels).

    A signal row is written for EVERY rendered id — including a not-attributed one
    and one whose row no longer resolves (``noContent``) — so the deferred
    rank-decile analysis has a denominator, not just the positives.
    tier/knowledgeType/ageBucket labels are skipped for a rendered id whose row
    doesn't resolve, since those name the ROW's own attributes; the memory/project
    labels still fire either way, which is why label_aggregate sources its top-level
    totals from scopeKind='memory' alone.
    """
    if not event.renderedIds:
        return [], []
    rows = (
        await session.execute(
            select(
                SessionMemory.id,
                SessionMemory.content,
                SessionMemory.tier,
                SessionMemory.knowledgeType,
                SessionMemory.ts,
            ).where(
                SessionMemory.userId == event.userId,
                SessionMemory.id.in_(event.renderedIds),
                not_subagent_hidden(event.userId),
            )
        )
    ).all()
    by_id = {row.id: row for row in rows}

    signals: list[tuple[int, bool, str]] = []
    labels: list[tuple[str, str | None, str]] = []
    for memory_id in event.renderedIds:
        row = by_id.get(memory_id)
        result = detect_attribution(assistant_text, row.content if row else "")
        signals.append((memory_id, result.attributed, result.method))
        label = _outcome_label(result.method)
        labels.append(("memory", str(memory_id), label))
        labels.append(("project", event.project, label))
        if row is not None:
            labels.append(("tier", row.tier, label))
            labels.append(("knowledgeType", row.knowledgeType, label))
            labels.append(("ageBucket", _age_bucket(event.ts, row.ts), label))
    return signals, labels


class _ScoringStageError(Exception):
    def __init__(self, stage: str, cause: Exception) -> None:
        super().__init__(safe_exc_text(cause))
        self.stage = stage


async def _score_event(
    session: AsyncSession, event: MemoryInjectionEvent, scored_at: str
) -> frozenset[str]:
    """Score one event: join to its assistant reply, run the attribution detector,
    persist.

    A join miss stamps signalsAt with no signal rows — the event IS fully examined
    (there will never be a reply to join to later), it simply yielded nothing to
    score.
    """
    stage = "reply"
    completed = set()
    try:
        assistant_text = await _find_assistant_reply(session, event)
        completed.add(stage)
        if assistant_text is None:
            stage = "signals"
            await write_signals(session, event, signals_at=scored_at)
            return frozenset((*completed, stage))

        stage = "rendered"
        signals, labels = await _score_rendered_rows(session, event, assistant_text)
        completed.add(stage)
        stage = "signals"
        await write_signals(session, event, signals_at=scored_at, signals=signals)
        completed.add(stage)
        if labels:
            stage = "labels"
            await record_labels(session, user_id=event.userId, seen_at=scored_at, labels=labels)
            completed.add(stage)
        return frozenset(completed)
    except Exception as exc:
        raise _ScoringStageError(stage, exc) from exc


# ─── outcome instrument v2 ──────────────────────────────────────────

# Turns join back into one reply text with a blank line between them — the detector matches
# on tokens and 4-grams, so the separator only has to avoid welding the last word of one turn
# onto the first word of the next.
_TURN_SEPARATOR: Final = "\n\n"

# Bounds on the walk forward over LATER assistant turns of the same owner's session, applied
# together (whichever binds first wins), plus the next same-(owner, session) event as a third
# cap. Memory injected at turn N is typically used at N+1/N+2 once the tool results it
# triggered come back. Module constants, deliberately not operator knobs: the pre-registered
# spec fixes them so they cannot be tuned after the fact.
_WALK_FORWARD_MAX_TURNS: Final = 3
_WALK_FORWARD_MAX_SECONDS: Final = 900

# Placebo control bounds: same owner, DIFFERENT session, the preceding 7 days, clean reply
# length within +-20%, at most 200 raw assistant rows per owner in one batch's pool.
_PLACEBO_LOOKBACK_SECONDS: Final = 7 * 86400
_PLACEBO_LENGTH_TOLERANCE: Final = 0.20
_PLACEBO_POOL_LIMIT: Final = 200

REPLY_SOURCE_CORRELATED: Final = "correlated"
REPLY_SOURCE_CORRELATED_PLUS_WALKED: Final = "correlatedPlusWalked"
REPLY_SOURCE_WALKED_ONLY: Final = "walkedOnly"
REPLY_SOURCE_MISS: Final = "miss"
REPLY_SOURCE_UNPROCESSABLE: Final = "unprocessable"


@dataclass(frozen=True, slots=True)
class _Correlated:
    text: str
    latest_ts: str
    tool_use: bool


@dataclass(frozen=True, slots=True)
class _WalkPlan:
    user_id: str
    session_id: str
    anchor_ts: str
    ceiling_ts: str  # inclusive: event.ts + the walk window
    before_ts: str | None  # exclusive: the same owner+session's next event


@dataclass(frozen=True, slots=True)
class _ResolvedReply:
    text: str | None
    source: str


@dataclass(frozen=True, slots=True)
class _PlaceboCandidate:
    session_id: str
    correlation_id: str
    text: str
    ts: str


_MISS: Final = _ResolvedReply(text=None, source=REPLY_SOURCE_MISS)


def _iso_at(moment: datetime) -> str:
    """*moment* in store.now_iso()'s fixed-width ``…mmmZ`` shape — not ``.isoformat()``,
    whose ``+00:00`` offset sorts BEFORE ``Z`` at the very same instant and would mis-order a
    bound against the ts strings these columns hold."""
    utc = moment.astimezone(UTC)
    return utc.strftime("%Y-%m-%dT%H:%M:%S.") + f"{utc.microsecond // 1000:03d}Z"


def _shift(event_ts: str, seconds: int) -> str | None:
    """*event_ts* moved by *seconds* in fixed-width form, or None when it does not parse."""
    return (
        None
        if (moment := _parse_iso(event_ts)) is None
        else _iso_at(moment + timedelta(seconds=seconds))
    )


def _maturation_ceiling() -> str:
    """The newest v2 event ts a tick may score: anything younger is held until the
    walk-forward window of its follow-up turns has elapsed, because signalsAt forecloses
    them permanently on the very next tick."""
    return _iso_at(datetime.now(UTC) - timedelta(seconds=_WALK_FORWARD_MAX_SECONDS))


def _composite_key(event: MemoryInjectionEvent) -> tuple[str, str, str] | None:
    """(owner, session, correlation) — the ONLY key a v2 reply join uses. A NULL part yields
    None in Python before any query is built: ``col == NULL`` compiles to ``IS NULL`` and
    would sweep up every other unattributed row, including imported rows."""
    if event.sessionId is None or event.correlationId is None:
        return None
    return event.userId, event.sessionId, event.correlationId


def _valid_rendered_chars(event: MemoryInjectionEvent) -> list[int] | None:
    """The event's kept-length array when it is usable, else None. Usable means a list of
    non-negative ints exactly parallel to renderedIds — anything else is a measurement that
    cannot be trusted, never a cue to fall back to scoring the full stored content."""
    chars = event.renderedChars
    if not isinstance(chars, list) or len(chars) != len(event.renderedIds):
        return None
    if any(type(n) is not int or n < 0 for n in chars):
        return None
    return chars


async def _fetch_correlated_replies(
    session: AsyncSession, events: Sequence[MemoryInjectionEvent]
) -> dict[int, _Correlated]:
    """event id -> every assistant turn sharing the event's owner, session AND correlation,
    joined in ts order, with the latest turn's ts and whether any turn carried a tool_use.

    ONE query for the whole batch. ALL matching turns, not the earliest: on a tool-use turn
    the first assistant row is a few-word preamble before the tool call, and scoring that
    alone starves the detector's length floor. The owner predicate is part of the composite
    key in SQL, so no other owner's turn can ever be selected; grouping happens on the full
    key too, never on correlationId alone.
    """
    keys = {key for event in events if (key := _composite_key(event)) is not None}
    if not keys:
        return {}
    rows = (
        await session.execute(
            select(
                MemoryCaptureTurn.userId,
                MemoryCaptureTurn.sessionId,
                MemoryCaptureTurn.correlationId,
                MemoryCaptureTurn.content,
                MemoryCaptureTurn.ts,
                MemoryCaptureTurn.toolUses,
            )
            .where(
                tuple_(
                    MemoryCaptureTurn.userId, MemoryCaptureTurn.sessionId, MemoryCaptureTurn.correlationId
                ).in_(keys),
                MemoryCaptureTurn.role == "assistant",
            )
            .order_by(MemoryCaptureTurn.ts, MemoryCaptureTurn.id)
        )
    ).all()
    grouped: defaultdict[tuple[str, str, str], list[Any]] = defaultdict(list)
    for row in rows:
        grouped[(row.userId, row.sessionId, row.correlationId)].append(row)
    return {
        event.id: _Correlated(
            text=_TURN_SEPARATOR.join(turn.content for turn in turns),
            latest_ts=turns[-1].ts,
            tool_use=any(turn.toolUses is not None for turn in turns),
        )
        for event in events
        if (key := _composite_key(event)) is not None and (turns := grouped.get(key))
    }


def _walk_plan(
    event: MemoryInjectionEvent, anchor_ts: str, next_event_ts: str | None
) -> _WalkPlan | None:
    """*event*'s walk bounds, or None when it cannot be walked.

    The ceiling is ``event.ts`` + the window — the event's OWN ts, so the window agrees
    exactly with the maturation ceiling that holds the event back. The next event of the same
    owner and session is an EXCLUSIVE upper bound: a turn at or after it could equally be
    that event's own, and a tie at the boundary goes to the later event.
    """
    if (
        event.sessionId is None
        or (ceiling_ts := _shift(event.ts, _WALK_FORWARD_MAX_SECONDS)) is None
    ):
        return None
    if anchor_ts >= ceiling_ts or (next_event_ts is not None and anchor_ts >= next_event_ts):
        return None
    return _WalkPlan(event.userId, event.sessionId, anchor_ts, ceiling_ts, next_event_ts)


async def _fetch_walk_forward_turns(
    session: AsyncSession, plans: Mapping[int, _WalkPlan]
) -> dict[int, str]:
    """event id -> the next few assistant turns of that event's own owner and session, joined.

    ONE query for the whole batch, one OR branch per DISTINCT window so the fetched rows stay
    bounded by (assistant turns in one window) x (distinct windows) rather than a session's
    whole history. The per-event anchor, ceiling, next-event cap and turn cap are re-applied
    in Python: the branches are OR'd into one result set, so a row matched by one event's
    window is still returned for a same-session event whose own window excludes it.
    ``correlationId IS NOT NULL`` excludes imported rows, which share a sessionId with
    live rows but were not produced by a proxied request.
    """
    if not plans:
        return {}
    rows = (
        await session.execute(
            select(
                MemoryCaptureTurn.userId,
                MemoryCaptureTurn.sessionId,
                MemoryCaptureTurn.ts,
                MemoryCaptureTurn.content,
            )
            .where(
                MemoryCaptureTurn.role == "assistant",
                MemoryCaptureTurn.correlationId.is_not(None),
                or_(
                    *(
                        and_(
                            MemoryCaptureTurn.userId == plan.user_id,
                            MemoryCaptureTurn.sessionId == plan.session_id,
                            MemoryCaptureTurn.ts > plan.anchor_ts,
                            MemoryCaptureTurn.ts <= plan.ceiling_ts,
                        )
                        for plan in dict.fromkeys(plans.values())
                    )
                ),
            )
            .order_by(MemoryCaptureTurn.ts, MemoryCaptureTurn.id)
        )
    ).all()
    by_session: defaultdict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for row in rows:
        by_session[(row.userId, row.sessionId)].append((row.ts, row.content))
    walked: dict[int, str] = {}
    for event_id, plan in plans.items():
        turns = [
            content
            for ts, content in by_session.get((plan.user_id, plan.session_id), ())
            if plan.anchor_ts < ts <= plan.ceiling_ts
            and (plan.before_ts is None or ts < plan.before_ts)
        ][:_WALK_FORWARD_MAX_TURNS]
        if turns:
            walked[event_id] = _TURN_SEPARATOR.join(turns)
    return walked


def _combine(correlated: _Correlated | None, walked: str | None) -> _ResolvedReply:
    """The text to score, tagged with its provenance."""
    if walked is None:
        if correlated is None:
            return _MISS
        return _ResolvedReply(correlated.text, REPLY_SOURCE_CORRELATED)
    if correlated is None:
        return _ResolvedReply(walked, REPLY_SOURCE_WALKED_ONLY)
    return _ResolvedReply(
        f"{correlated.text}{_TURN_SEPARATOR}{walked}", REPLY_SOURCE_CORRELATED_PLUS_WALKED
    )


async def _resolve_replies(
    session: AsyncSession,
    events: Sequence[MemoryInjectionEvent],
    correlated: Mapping[int, _Correlated],
) -> dict[int, _ResolvedReply]:
    """Every event's reply text and provenance, walking forward at most ONCE per batch.

    The correlated aggregate alone when it already clears the walk trigger (>= 200 clean
    characters and no tool_use); otherwise the aggregate plus whatever the bounded walk
    adds, since a short preamble is still part of what the model said.

    THE WALK IS ONLY SOUND WHILE THE SESSION-PINNED LEDGER IS ON, so it is gated on that same
    knob through the accessor the injection path reads: with the ledger on, later requests
    of the session replay this event's frozen block, so the model that wrote their turns
    genuinely had it in context. With it off, a tool-loop follow-up gets no recall and turn
    N+1 never saw event N's memory, so attributing against it would be the wrong signal. The
    knob is GLOBAL, read at scoring time: it is not evidence that any particular later
    request replayed this block.

    An event with no (owner, session, correlation) key is a miss and never walks: a walk with
    a weaker key would broaden the join.
    """
    keyed = [event for event in events if _composite_key(event) is not None]
    triggered = [
        event
        for event in keyed
        if (hit := correlated.get(event.id)) is None
        or hit.tool_use
        or is_walk_trigger_reply(hit.text)
    ]
    walked: dict[int, str] = {}
    if triggered and memory_ledger_enabled():
        horizon = max(
            (end for event in triggered if (end := _shift(event.ts, _WALK_FORWARD_MAX_SECONDS))),
            default=None,
        )
        next_ts = (
            await select_next_event_ts(session, triggered, horizon_ts=horizon)
            if horizon is not None
            else {}
        )
        plans = {
            event.id: plan
            for event in triggered
            if (
                plan := _walk_plan(
                    event,
                    hit.latest_ts if (hit := correlated.get(event.id)) else event.ts,
                    next_ts.get(event.id),
                )
            )
            is not None
        }
        walked = await _fetch_walk_forward_turns(session, plans)
    return {
        event.id: _combine(correlated.get(event.id), walked.get(event.id))
        if _composite_key(event) is not None
        else _MISS
        for event in events
    }


def _placebo_recency_key(ts: str) -> float:
    """Sort key where the NEWER ts is smaller (``min()`` picks it) and a ts that fails to
    parse ranks last."""
    return float("inf") if (moment := _parse_iso(ts)) is None else -moment.timestamp()


async def _fetch_placebo_pool(
    session: AsyncSession, events: Sequence[MemoryInjectionEvent]
) -> dict[str, list[_PlaceboCandidate]]:
    """owner -> every same-owner candidate reply eligible as a placebo for *events*: all
    assistant turns of one (session, correlation), joined like the real reply, from the 7 days
    before each event.

    ONE query for the whole batch, one OR branch per DISTINCT (owner, window), capped at
    _PLACEBO_POOL_LIMIT raw assistant rows per owner by a ``row_number()`` window (newest
    first) so a pathologically chatty owner cannot pull an unbounded pool. The cap is over the
    union of that owner's windows in the batch, so a backlog spanning weeks may leave an older
    event with fewer candidates — which only ever means "no placebo" (absent), never a false
    one. Every branch carries the owner predicate; a candidate with a NULL session or
    correlation is excluded in SQL, because it can be proven neither different nor joinable.
    The different-SESSION exclusion is _select_placebo's, since one pool serves several events
    that each exclude their own session.
    """
    windows = dict.fromkeys(
        (event.userId, start, event.ts)
        for event in events
        if (start := _shift(event.ts, -_PLACEBO_LOOKBACK_SECONDS)) is not None
    )
    if not windows:
        return {}
    ranked = (
        select(
            MemoryCaptureTurn.id,
            MemoryCaptureTurn.userId,
            MemoryCaptureTurn.sessionId,
            MemoryCaptureTurn.correlationId,
            MemoryCaptureTurn.content,
            MemoryCaptureTurn.ts,
            func.row_number()
            .over(
                partition_by=MemoryCaptureTurn.userId,
                order_by=(MemoryCaptureTurn.ts.desc(), MemoryCaptureTurn.id.desc()),
            )
            .label("rn"),
        )
        .where(
            MemoryCaptureTurn.role == "assistant",
            MemoryCaptureTurn.sessionId.is_not(None),
            MemoryCaptureTurn.correlationId.is_not(None),
            or_(
                *(
                    and_(
                        MemoryCaptureTurn.userId == user_id,
                        MemoryCaptureTurn.ts > start,
                        MemoryCaptureTurn.ts <= end,
                    )
                    for user_id, start, end in windows
                )
            ),
        )
        .subquery()
    )
    rows = (
        await session.execute(
            select(
                ranked.c.userId,
                ranked.c.sessionId,
                ranked.c.correlationId,
                ranked.c.content,
                ranked.c.ts,
            )
            .where(ranked.c.rn <= _PLACEBO_POOL_LIMIT)
            .order_by(ranked.c.ts, ranked.c.id)
        )
    ).all()
    grouped: defaultdict[tuple[str, str, str], list[Any]] = defaultdict(list)
    for row in rows:
        grouped[(row.userId, row.sessionId, row.correlationId)].append(row)
    pool: defaultdict[str, list[_PlaceboCandidate]] = defaultdict(list)
    for (user_id, session_id, correlation_id), turns in grouped.items():
        pool[user_id].append(
            _PlaceboCandidate(
                session_id=session_id,
                correlation_id=correlation_id,
                text=_TURN_SEPARATOR.join(turn.content for turn in turns),
                ts=turns[-1].ts,
            )
        )
    return dict(pool)


def _select_placebo(
    candidates: Sequence[_PlaceboCandidate],
    *,
    session_id: str | None,
    reply_length: int,
    window_start: str,
    window_end: str,
) -> _PlaceboCandidate | None:
    """The one candidate the placebo control scores against: a DIFFERENT session, ts inside
    (*window_start*, *window_end*], clean length within the tolerance of *reply_length* — the
    nearest length wins, ties broken by newest ts, then correlation id, then session id, so the
    choice is reproducible from the same pool on a re-run. *candidates* is already one owner's.

    None when nothing qualifies — a real absence, never a coin flip: an owner with everything in
    one session, or nothing length-matched, contributes no placebo rather than a false one.
    """
    tolerance = reply_length * _PLACEBO_LENGTH_TOLERANCE
    eligible = [
        (abs(length - reply_length), candidate)
        for candidate in candidates
        if candidate.session_id != session_id
        and window_start < candidate.ts <= window_end
        and abs((length := clean_reply_length(candidate.text)) - reply_length) <= tolerance
    ]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda pair: (
            pair[0],
            _placebo_recency_key(pair[1].ts),
            pair[1].correlation_id,
            pair[1].session_id,
        ),
    )[1]


async def _resolve_placebos(
    session: AsyncSession,
    events: Sequence[MemoryInjectionEvent],
    resolved: Mapping[int, _ResolvedReply],
) -> dict[int, str]:
    """event id -> the placebo reply text for every event that has rendered rows and a real
    reply to length-match against. Absent — never a null entry — when no candidate qualified."""
    eligible = [
        (event, text)
        for event in events
        if event.renderedIds
        and (text := resolved[event.id].text) is not None
        and clean_reply_length(text) > 0
    ]
    if not eligible:
        return {}
    pool = await _fetch_placebo_pool(session, [event for event, _ in eligible])
    placebos: dict[int, str] = {}
    for event, text in eligible:
        start = _shift(event.ts, -_PLACEBO_LOOKBACK_SECONDS)
        if start is None:
            continue
        chosen = _select_placebo(
            pool.get(event.userId, ()),
            session_id=event.sessionId,
            reply_length=clean_reply_length(text),
            window_start=start,
            window_end=event.ts,
        )
        if chosen is not None:
            placebos[event.id] = chosen.text
    return placebos


def _v2(base: str) -> str:
    return f"{base}.v2"


_MEASURED_LABELS: Final = frozenset({_LABEL_ATTRIBUTED, _LABEL_NEUTRAL})


async def _score_rendered_rows_v2(
    session: AsyncSession,
    event: MemoryInjectionEvent,
    rendered_chars: Sequence[int],
    reply_text: str,
    placebo_text: str | None,
) -> tuple[list[tuple[int, bool, str]], list[str | None], list[tuple[str, str | None, str]]]:
    """Score every rendered id against *reply_text* (and *placebo_text* when given), using
    only the PREFIX of each row the model was shown. Returns (signals, placebo methods,
    labels), signals and placebo methods parallel.

    The prefix is the row's content normalized exactly as the packing loop rendered it
    (shared render_text), cut at the recorded kept length, then un-escaped back to the row's
    own voice. A row that no longer resolves scores as ``noContent`` (unscored). If the stored
    row was edited after rendering the prefix is the CURRENT text's prefix — a length bounds
    exposure, it is not a snapshot.

    Real labels go to the ".v2" scopes. When a placebo exists, each resolvable row ALSO writes
    one pairedTier.v2 and one placeboTier.v2 label keyed by tier, and only for jointly
    measurable pairs: when either side is unscored, both sides write ``unscored``. That keeps
    the two tier denominators identical by construction, with the excluded pairs visible as
    coverage rather than as a hidden shrinkage of one side.
    """
    rows = (
        await session.execute(
            select(
                SessionMemory.id,
                SessionMemory.content,
                SessionMemory.tier,
                SessionMemory.knowledgeType,
                SessionMemory.ts,
            ).where(
                SessionMemory.userId == event.userId,
                SessionMemory.id.in_(event.renderedIds),
                not_subagent_hidden(event.userId),
            )
        )
    ).all()
    by_id = {row.id: row for row in rows}

    signals: list[tuple[int, bool, str]] = []
    placebo_methods: list[str | None] = []
    labels: list[tuple[str, str | None, str]] = []
    for memory_id, kept in zip(event.renderedIds, rendered_chars, strict=True):
        row = by_id.get(memory_id)
        memory_text = unescape_forged_tags(rendered_row_content(row.content)[:kept]) if row else ""
        result = detect_attribution(reply_text, memory_text)
        placebo = (
            detect_attribution(placebo_text, memory_text) if placebo_text is not None else None
        )
        signals.append((memory_id, result.attributed, result.method))
        placebo_methods.append(None if placebo is None else placebo.method)
        label = _outcome_label(result.method)
        labels.append((_v2("memory"), str(memory_id), label))
        labels.append((_v2("project"), event.project, label))
        if row is None:
            continue
        labels.append((_v2("tier"), row.tier, label))
        labels.append((_v2("knowledgeType"), row.knowledgeType, label))
        labels.append((_v2("ageBucket"), _age_bucket(event.ts, row.ts), label))
        if placebo is not None:
            placebo_label = _outcome_label(placebo.method)
            paired = {label, placebo_label} <= _MEASURED_LABELS
            labels.append((PAIRED_TIER_SCOPE, row.tier, label if paired else _LABEL_UNSCORED))
            labels.append(
                (PLACEBO_TIER_SCOPE, row.tier, placebo_label if paired else _LABEL_UNSCORED)
            )
    return signals, placebo_methods, labels


async def _score_v2_event(
    session: AsyncSession,
    event: MemoryInjectionEvent,
    scored_at: str,
    reply: _ResolvedReply,
    placebo_text: str | None,
) -> frozenset[str]:
    """Score one v2 event against its already-resolved *reply*.

    An event whose length array is unusable is stamped ``unprocessable`` with no signal and no
    label rows: there is no trustworthy prefix to score, and scoring the full stored content
    instead — or writing a neutral label — would manufacture a measurement. A join miss is
    stamped ``miss`` with no labels either (it is countable from replySource, not from the
    label store). The signals, labels, watermark and reply source commit together with the
    batch, so a failed attempt leaves the event untouched and a retry cannot double-count.
    """
    stage = "reply"
    completed = {stage}
    try:
        if (rendered_chars := _valid_rendered_chars(event)) is None:
            stage = "signals"
            await write_signals(
                session, event, signals_at=scored_at, reply_source=REPLY_SOURCE_UNPROCESSABLE
            )
            return frozenset((*completed, stage))
        if not event.renderedIds:
            stage = "signals"
            await write_signals(session, event, signals_at=scored_at)
            return frozenset((*completed, stage))
        if reply.text is None:
            stage = "signals"
            await write_signals(session, event, signals_at=scored_at, reply_source=reply.source)
            return frozenset((*completed, stage))
        stage = "rendered"
        signals, placebo_methods, labels = await _score_rendered_rows_v2(
            session, event, rendered_chars, reply.text, placebo_text
        )
        completed.add(stage)
        stage = "signals"
        await write_signals(
            session,
            event,
            signals_at=scored_at,
            signals=signals,
            reply_source=reply.source,
            placebo_methods=placebo_methods,
        )
        completed.add(stage)
        if labels:
            stage = "labels"
            await record_labels(session, user_id=event.userId, seen_at=scored_at, labels=labels)
            completed.add(stage)
        return frozenset(completed)
    except Exception as exc:
        raise _ScoringStageError(stage, exc) from exc


async def _prepare_v2(
    session: AsyncSession, events: Sequence[MemoryInjectionEvent]
) -> tuple[dict[int, _ResolvedReply], dict[int, str]]:
    """Reply resolution and placebo selection for a batch's v2 events — every batched query
    on this path runs ONCE for the whole batch, never once per event. Events with an unusable
    length array are excluded up front: nothing they would join to can be scored."""
    usable = [
        event for event in events if _valid_rendered_chars(event) is not None and event.renderedIds
    ]
    correlated = await _fetch_correlated_replies(session, usable)
    resolved = await _resolve_replies(session, usable, correlated)
    return resolved, await _resolve_placebos(session, usable, resolved)


def effective_injection_signal_batch_size() -> int:
    """Effective outcome-scorer batch size: admin server setting first, env fallback.

    Read fresh every tick (never cached), so narrowing this after a wedge takes
    effect on the very next tick with no redeploy.
    """
    return int_setting(
        "memoryInjectionSignalBatchSize",
        env_default=get_settings().memory_injection_signal_batch_size,
        lo=1,
        hi=5000,
    )


def effective_injection_signal_scan_interval_sec() -> int:
    """Effective outcome-scorer tick cadence: admin server setting first, env fallback.

    A deploy-time ``MEMORY_INJECTION_SIGNAL_SCAN_INTERVAL_SEC <= 0`` stays the hard off
    switch and is answered with 0 before the resolver's lo=5 clamp can turn it into a
    cadence. The env value is fixed for the process, so the start gate and the per-tick
    read below can never disagree and a started loop never sees 0.
    """
    if (env := get_settings().memory_injection_signal_scan_interval_sec) <= 0:
        return 0
    return int_setting("memoryInjectionSignalScanIntervalSec", env_default=env, lo=5, hi=86_400)


class _BatchScoringError(Exception):
    """Raised when a batch attempt fails after its rows were selected; carries the
    ids that were attempted (and therefore NOT committed — nothing in the attempt
    partially persists), so a caller degrading and retrying never has to re-query
    for them."""

    def __init__(self, event_ids: Sequence[int], cause: Exception, *, stage: str = "score") -> None:
        # safe_exc_text, not str(cause): a DBAPIError renders its failing statement
        # AND bound parameters in str(), and this worker's writes are one exception
        # class away from a credential-adjacent table on the same pool -- match
        # the host application's identical worker-scaffold precedent rather than risk it.
        super().__init__(safe_exc_text(cause))
        self.event_ids = list(event_ids)
        self.stage = stage


class _ScoredBatch(list[int]):
    def __init__(self, event_ids: Sequence[int], completed_stages: set[str]) -> None:
        super().__init__(event_ids)
        self.completed_stages = frozenset(completed_stages)


async def _process_batch(
    sm: async_sessionmaker[AsyncSession], *, limit: int, offset: int = 0
) -> Sequence[int]:
    """Attempt to score up to *limit* unscored events, skipping the first *offset*
    rows of select_unscored's deterministic (ts, id) order, in one session, one
    commit. Returns the ids scored on success. Raises _BatchScoringError —
    carrying the ids that were selected but NOT committed — on any failure, so the
    degrade-and-retry caller always knows which row(s) it was attempting.
    """
    async with sm() as session:
        events = await select_unscored(
            session, limit=limit, offset=offset, v2_mature_before=_maturation_ceiling()
        )
        if not events:
            return []
        event_ids = [event.id for event in events]
        scored_at = now_iso()
        stage = "score"
        completed_stages = {stage}
        try:
            v2_events = [e for e in events if e.scorerVersion == SCORER_VERSION_V2]
            stage = "reply"
            replies, placebos = await _prepare_v2(session, v2_events) if v2_events else ({}, {})
            stage = "score"
            for event in events:
                if event.scorerVersion == SCORER_VERSION_V2:
                    completed_stages.update(
                        await _score_v2_event(
                            session,
                            event,
                            scored_at,
                            replies.get(event.id, _MISS),
                            placebos.get(event.id),
                        )
                    )
                else:
                    completed_stages.update(await _score_event(session, event, scored_at) or ())
            stage = "commit"
            await session.commit()
            completed_stages.add(stage)
        except _ScoringStageError as exc:
            raise _BatchScoringError(event_ids, exc, stage=exc.stage) from exc
        except Exception as exc:
            raise _BatchScoringError(event_ids, exc, stage=stage) from exc
        return _ScoredBatch(event_ids, completed_stages)


async def _quarantine_event(sm: async_sessionmaker[AsyncSession], event_id: int) -> None:
    """Stamp *event_id* scored with zero signal rows — the same terminal shape a
    join-miss already uses — in its own committed transaction, independent of
    whatever batch attempt led to this decision. No new column: a quarantined event is
    operationally indistinguishable from a join-miss downstream (neither produces a
    signal or label row) — the WARNING log below is what an operator greps for to
    tell the two apart.
    """
    async with sm() as session:
        event = await session.get(MemoryInjectionEvent, event_id)
        if event is None or event.signalsAt is not None:
            return  # already resolved by a concurrent color or a later tick
        await write_signals(
            session,
            event,
            signals_at=now_iso(),
            reply_source=(
                REPLY_SOURCE_UNPROCESSABLE if event.scorerVersion == SCORER_VERSION_V2 else None
            ),
        )
        await session.commit()
    logger.warn(
        f"[{_LABEL}] quarantined event {event_id}: failed scoring alone across 2+ "
        f"ticks while the row behind it scored cleanly in the same tick — stamped "
        f"signalsAt with no signal rows, the same terminal shape as a join-miss"
    )


async def _handle_isolated_head(
    sm: async_sessionmaker[AsyncSession], error: _BatchScoringError
) -> int:
    """The size-1 attempt at the current head failed on its own. Tracks how many
    DISTINCT ticks this SAME head has now failed alone (signal 1 of quarantine's
    gate) and probes whether the row immediately behind it — select_unscored's
    offset=1 — commits its own identical solo attempt cleanly in THIS tick (signal
    2: proves the DB/worker is otherwise healthy, so the failure is row-specific,
    not a systemic outage). Quarantines only once both agree; a single bad tick
    alone — even a repeat of THIS tick's own evidence — is never enough.
    """
    global _consecutive_clean_batches

    head_id = error.event_ids[0]
    _consecutive_clean_batches = 0
    _isolated_failure_ticks[head_id] = _isolated_failure_ticks.get(head_id, 0) + 1

    neighbor_scored: Sequence[int] = ()
    try:
        neighbor_scored = await _process_batch(sm, limit=1, offset=1)
    except _BatchScoringError as exc:
        logger.warn(f"[{_LABEL}] neighbor probe behind event {head_id} also failed: {exc}")

    for scored_id in neighbor_scored:
        _isolated_failure_ticks.pop(scored_id, None)

    if (
        _isolated_failure_ticks[head_id] >= 2
        and isinstance(neighbor_scored, _ScoredBatch)
        and error.stage in neighbor_scored.completed_stages
    ):
        await _quarantine_event(sm, head_id)
        _isolated_failure_ticks.pop(head_id, None)

    return len(neighbor_scored)


class _DrainResult(NamedTuple):
    scored: int
    hit_floor: bool  # even a lone attempt at the head failed -- end the tick here
    drained: bool  # fewer unscored events existed than requested -- backlog is empty


async def _drain_one_batch(sm: async_sessionmaker[AsyncSession], ceiling: int) -> _DrainResult:
    """One batch attempt at the current adaptive size, reseeded/clamped to *ceiling*
    on every call so a lowered admin ceiling takes effect immediately (a raised one
    only widens what regrowth may climb back to, gradually). Halves on failure down
    to a lone head event before giving up for this tick.
    """
    global _adaptive_batch_size, _consecutive_clean_batches

    _adaptive_batch_size = (
        ceiling if _adaptive_batch_size is None else min(_adaptive_batch_size, ceiling)
    )
    size = _adaptive_batch_size
    degraded = False
    last_error: _BatchScoringError | None = None
    while size >= 1:
        try:
            scored_ids = await _process_batch(sm, limit=size)
        except _BatchScoringError as exc:
            logger.warn(
                f"[{_LABEL}] batch of {size} ({len(exc.event_ids)} events) failed scoring: {exc}"
            )
            last_error = exc
            degraded = True
            size //= 2
            continue
        for scored_id in scored_ids:
            _isolated_failure_ticks.pop(scored_id, None)
        if degraded:
            _adaptive_batch_size = size
            _consecutive_clean_batches = 0
        else:
            _consecutive_clean_batches += 1
            if _consecutive_clean_batches >= _CLEAN_STREAK_TO_REGROW:
                _adaptive_batch_size = min(_adaptive_batch_size * 2, ceiling)
                _consecutive_clean_batches = 0
        return _DrainResult(len(scored_ids), False, len(scored_ids) < size)

    assert last_error is not None
    _adaptive_batch_size = 1
    scored = await _handle_isolated_head(sm, last_error)
    return _DrainResult(scored, True, False)


async def run_memory_injection_signal_scan() -> int:
    """One tick: drain the unscored backlog in bounded batches, guarded by the
    advisory lock so at most one deploy color scores a given event. Restamps the
    heartbeat after every completed batch since a full multi-batch tick can
    outlive the watchdog's stale window.

    The per-batch size is adaptive (see _drain_one_batch); a tick that reaches a
    lone failing head ends there rather than draining past it (_handle_isolated_head)
    per the module docstring.
    """
    settings = get_settings()
    ceiling = effective_injection_signal_batch_size()
    sm = get_memory_sessionmaker()
    total = 0
    async with try_advisory_lock(_ADVISORY_LOCK_KEY) as acquired:
        if not acquired:
            logger.debug(f"[{_LABEL}] another color holds the lock, skipping tick")
            return 0
        for _ in range(settings.periodic_prune_max_batches_per_tick):
            result = await _drain_one_batch(sm, ceiling)
            total += result.scored
            touch_heartbeat(_LABEL)
            if result.hit_floor or result.drained:
                break
    return total


def start_memory_injection_signal_scan() -> None:
    global _task
    if effective_injection_signal_scan_interval_sec() <= 0:
        return
    loop = run_periodic(
        run_memory_injection_signal_scan,
        effective_injection_signal_scan_interval_sec,
        label=_LABEL,
    )
    _task = start_periodic(_task, loop, start_log=f"[{_LABEL}] background sweep started")


async def stop_memory_injection_signal_scan() -> None:
    global _task
    await stop_periodic(_task)
    _task = None


def _reset_state() -> None:
    """Clear the adaptive batch-size + quarantine tracking. For testing only."""
    global _adaptive_batch_size, _consecutive_clean_batches
    _adaptive_batch_size = None
    _consecutive_clean_batches = 0
    _isolated_failure_ticks.clear()


__all__ = [
    "effective_injection_signal_batch_size",
    "effective_injection_signal_scan_interval_sec",
    "run_memory_injection_signal_scan",
    "start_memory_injection_signal_scan",
    "stop_memory_injection_signal_scan",
]
