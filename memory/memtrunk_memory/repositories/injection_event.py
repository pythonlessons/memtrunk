"""Repository for MemoryInjectionEvent rows (per-injection event record).

Memory-domain on the memory pool. Imports only memory's own models and SQLAlchemy.
Rows hold only ids, counts and enums derived from each recall — never recalled content,
never query text, never rendered block text; the query text
lives in memory_injection_query.

delete_old also reaches memory_injection_signal, the only other table this module touches:
those rows are per-event scorer scratch keyed solely on an event id, so the event sweep is
the sole thing that can ever remove them.

select_unscored, select_next_event_ts and write_signals serve the outcome scorer
(memory/observability/injection_signal_worker.py). write_signals is the only writer
of MemoryInjectionSignal rows.

Outcome instrument v2 adds an opt-in per-event ``renderedChars`` / ``scorerVersion``
record, a maturation-aware ``select_unscored`` and an owner+session-scoped next-event lookup.
Every v2 parameter defaults to the pre-v2 behavior, so a v1 caller is untouched.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Final, cast

from sqlalchemy import ColumnElement, CursorResult, delete, or_, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryInjectionEvent, MemoryInjectionSignal

SCORER_VERSION_V2: Final = 2
SEEDED_OUTCOME: Final = "seeded"


async def record(
    session: AsyncSession,
    *,
    ts: str,
    correlation_id: str | None,
    user_id: str,
    session_id: str | None,
    agent_id: str | None,
    parent_agent_id: str | None,
    project: str | None,
    outcome: str,
    top_relevance: float | None,
    row_count: int,
    injected_chars: int,
    candidate_ids: list[int],
    candidate_scores: list[float | None],
    candidate_dense_scores: list[float | None],
    rendered_ids: list[int],
    pool_ids: list[int],
    config_fingerprint: str | None,
    rendered_chars: list[int] | None = None,
    candidate_features: dict[str, Any] | None = None,
    selector_experiment: dict[str, Any] | None = None,
    inblock_dedup: dict[str, Any] | None = None,
    subagent_recall_mode: str | None = None,
    recall_origin: str | None = None,
) -> int:
    """Append one MemoryInjectionEvent row and return its id (caller commits). Append-only — no
    ON CONFLICT. The row is flushed so the id exists for a sibling row in the same transaction.

    *rendered_chars* (parallel to *rendered_ids*) is the opt-in outcome-instrument-v2 record;
    when given, the event is stamped ``scorerVersion`` 2. None leaves both columns NULL — the
    legacy shape every pre-v2 event has.

    *subagent_recall_mode* and *recall_origin* stamp the subagent recall arm. Both stay None on a
    request without an agent id. The ``seeded`` outcome (``SEEDED_OUTCOME``) is a ledger copy
    with counts only, and no reader below selects it.
    """
    event = MemoryInjectionEvent(
        ts=ts,
        correlationId=correlation_id,
        userId=user_id,
        sessionId=session_id,
        agentId=agent_id,
        parentAgentId=parent_agent_id,
        project=project,
        outcome=outcome,
        topRelevance=top_relevance,
        rowCount=row_count,
        injectedChars=injected_chars,
        candidateIds=candidate_ids,
        candidateScores=candidate_scores,
        candidateDenseScores=candidate_dense_scores,
        renderedIds=rendered_ids,
        poolIds=pool_ids,
        configFingerprint=config_fingerprint,
        renderedChars=rendered_chars,
        scorerVersion=None if rendered_chars is None else SCORER_VERSION_V2,
        candidateFeatures=candidate_features,
        selectorExperiment=selector_experiment,
        inblockDedup=inblock_dedup,
        subagentRecallMode=subagent_recall_mode,
        recallOrigin=recall_origin,
    )
    session.add(event)
    await session.flush()
    return event.id


async def delete_old(
    session: AsyncSession, cutoff_iso: str, *, limit: int, keep: ColumnElement[bool] | None = None
) -> int:
    """Delete at most *limit* events older than *cutoff_iso*, oldest first; return rowcount.

    *keep* is a predicate over MemoryInjectionEvent. An event for which it is true or NULL stays,
    with its signals. It filters before the limit, so kept rows never fill a batch.

    Also deletes the MemoryInjectionSignal rows belonging to those same event ids, in the
    SAME transaction and BEFORE the events: a signal row is per-event scorer scratch that
    must not outlive its event, and with no FKs nothing cascades on its own — the event id
    is the row's only handle, so an orphan could never be reached or cleaned again. The
    returned count is the EVENT rowcount alone, so the sweeper's `deleted < batch` drain
    terminator keeps counting events, not events plus signals.

    The doomed ids are materialized once rather than left as a subquery evaluated twice:
    `order_by(ts).limit(limit)` is not deterministic across ties, and two evaluations
    picking different id sets would strand signal rows behind surviving events.

    limit is required and has no unbounded variant -- callers drain via
    the gateway's chunked sweeper helper.
    """
    oldest = (
        select(MemoryInjectionEvent.id)
        .where(MemoryInjectionEvent.ts < cutoff_iso)
        .order_by(MemoryInjectionEvent.ts)
        .limit(limit)
    )
    if keep is not None:
        oldest = oldest.where(~keep)
    doomed = list((await session.scalars(oldest)).all())
    if not doomed:
        return 0
    await session.execute(
        delete(MemoryInjectionSignal).where(MemoryInjectionSignal.eventId.in_(doomed))
    )
    result = await session.execute(
        delete(MemoryInjectionEvent).where(MemoryInjectionEvent.id.in_(doomed))
    )
    return cast(CursorResult[Any], result).rowcount or 0


async def select_unscored(
    session: AsyncSession,
    *,
    limit: int,
    offset: int = 0,
    v2_mature_before: str | None = None,
) -> Sequence[MemoryInjectionEvent]:
    """Select up to *limit* not-yet-scored events, oldest first with a deterministic
    (ts, id) tie-break, skipping the first *offset* rows of that same order
    (bounded batch).

    "Unscored" means signalsAt IS NULL — the idempotence watermark: a join-miss
    event (no assistant reply found) is fully scored with zero signal rows, so the
    watermark is the only thing that can ever mark it done. A ``seeded`` event is never
    selected: it records a ledger copy, not a recall, so there is nothing to score.

    The (ts, id) tie-break — not ts alone — is what makes *offset* mean anything: two
    events sharing a ts would otherwise sort in an UNDEFINED relative order, so "the
    row immediately behind the head" (the outcome scorer's degrade-and-retry path,
    memory/observability/injection_signal_worker.py) could be a different row on
    every call instead of the SAME one each time.

    *v2_mature_before* is the outcome-instrument-v2 maturation ceiling: a scorerVersion-2
    event is held back until its ts is at or before it, because the v2 reply join walks
    forward over later assistant turns and ``signalsAt`` forecloses them permanently. Legacy
    (NULL scorerVersion) events are never held, so None — and every legacy event under any
    value — selects exactly what it always did. ts is a fixed-width ``…mmmZ`` string written
    by store.now_iso(), so the lexicographic ``<=`` is chronological.
    """
    predicate: ColumnElement[bool] = MemoryInjectionEvent.signalsAt.is_(None) & (
        MemoryInjectionEvent.outcome != SEEDED_OUTCOME
    )
    if v2_mature_before is not None:
        predicate = predicate & or_(
            MemoryInjectionEvent.scorerVersion.is_(None),
            MemoryInjectionEvent.ts <= v2_mature_before,
        )
    result = await session.scalars(
        select(MemoryInjectionEvent)
        .where(predicate)
        .order_by(MemoryInjectionEvent.ts, MemoryInjectionEvent.id)
        .limit(limit)
        .offset(offset)
    )
    return result.all()


async def select_next_event_ts(
    session: AsyncSession, events: Sequence[MemoryInjectionEvent], *, horizon_ts: str
) -> dict[int, str]:
    """For each of *events*, the ts of the very next OTHER event of the SAME owner and
    session — "next" meaning the earliest (ts, id) strictly after that event's own (ts, id),
    whatever its outcome except ``seeded``, which is a ledger copy and ends no reply window.
    An event id is absent when it has no sessionId or no later event
    exists at or before *horizon_ts*.

    ONE query for the whole batch (batching discipline). The owner predicate is in
    SQL, as a (userId, sessionId) row-value IN: sessionId is client-supplied and not unique
    across users, so matching it alone would pull other owners' timestamps into the result.
    A NULL sessionId is skipped in Python first — an equality against NULL never matches, but
    the guard keeps that explicit rather than relying on three-valued logic.
    """
    keyed = [event for event in events if event.sessionId is not None]
    if not keyed:
        return {}
    rows = (
        await session.execute(
            select(
                MemoryInjectionEvent.id,
                MemoryInjectionEvent.ts,
                MemoryInjectionEvent.userId,
                MemoryInjectionEvent.sessionId,
            )
            .where(
                tuple_(MemoryInjectionEvent.userId, MemoryInjectionEvent.sessionId).in_(
                    {(event.userId, event.sessionId) for event in keyed}
                ),
                MemoryInjectionEvent.ts >= min(event.ts for event in keyed),
                MemoryInjectionEvent.ts <= horizon_ts,
                MemoryInjectionEvent.outcome != SEEDED_OUTCOME,
            )
            .order_by(MemoryInjectionEvent.ts, MemoryInjectionEvent.id)
        )
    ).all()
    by_pair: defaultdict[tuple[str, str | None], list[tuple[str, int]]] = defaultdict(list)
    for row_id, row_ts, user_id, session_id in rows:
        by_pair[(user_id, session_id)].append((row_ts, row_id))
    return {
        event.id: later[0][0]
        for event in keyed
        if (
            later := [
                p for p in by_pair[(event.userId, event.sessionId)] if p > (event.ts, event.id)
            ]
        )
    }


async def write_signals(
    session: AsyncSession,
    event: MemoryInjectionEvent,
    *,
    signals_at: str,
    signals: Sequence[tuple[int, bool, str]] = (),
    reply_source: str | None = None,
    placebo_methods: Sequence[str | None] | None = None,
) -> None:
    """Stamp *event* scored and persist its per-memory attribution rows (caller commits).

    Always stamps signalsAt, even when *signals* is empty — a join-miss event is
    fully scored with zero signal rows, and the watermark must still advance so a
    later tick never re-examines it. *signals* is a sequence of (memoryId,
    attributed, method) triples, one per resolvable rendered id.

    The two keyword extras are outcome-instrument-v2 only and default to the v1 write:
    *reply_source* is the enum naming which reply population the event was scored against
    (an enum string, never content), and *placebo_methods* is parallel to *signals* — the
    detector method of each row's placebo reply, None where no placebo was eligible.
    """
    event.signalsAt = signals_at
    if reply_source is not None:
        event.replySource = reply_source
    for index, (memory_id, attributed, method) in enumerate(signals):
        session.add(
            MemoryInjectionSignal(
                eventId=event.id,
                memoryId=memory_id,
                attributed=attributed,
                method=method,
                placeboMethod=None if placebo_methods is None else placebo_methods[index],
            )
        )


__all__ = [
    "SCORER_VERSION_V2",
    "SEEDED_OUTCOME",
    "record",
    "delete_old",
    "select_unscored",
    "select_next_event_ts",
    "write_signals",
]
