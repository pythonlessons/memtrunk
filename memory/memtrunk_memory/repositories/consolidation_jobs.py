"""Repository for ConsolidationJob rows — the durable, claimable working->episodic
consolidation queue.

MemTrunk memory reliability feature. The
consolidation worker calls ``enqueue_idle_sessions`` (idempotent upsert, one row per
idle session), then ``claim_batch`` to atomically claim a fair, bounded slice.

CONCURRENCY INVARIANT: a session is claimed by AT MOST one worker at a time, so two
instances (blue-green colours) never double-digest the same session. ``claim_batch``
is a SINGLE conditional ``UPDATE ... RETURNING`` whose row set is chosen by a
round-robin (per-user ``ROW_NUMBER``) candidate sub-select:

- PostgreSQL wraps the candidate id-set in ``FOR UPDATE SKIP LOCKED`` so a concurrent
  claimer skips rows this transaction has locked — the two claimers partition the
  batch, never overlap.
- SQLite (test engine only) has no ``SKIP LOCKED``; the guarantee there is
  single-writer serialization plus the ``status='pending'`` re-check *inside* the same
  atomic UPDATE: the second writer only begins after the first commits, re-evaluates
  the candidate sub-select against the now-claimed rows, and so picks a disjoint set.

FAIRNESS: a ``pending`` row also honors ``nextAttemptAt`` — NULL (a freshly-enqueued or
plain-released job) is immediately claimable, matching legacy pending rows created
before this column was checked for them; a non-NULL future value is skipped by the
candidate sub-select the same way a ``failed`` row's backoff is. ``release()`` uses
this to DEFER a non-failure skip (Deep-memory gate off, over daily budget, or a
gate/budget lookup error) out of the claim window instead of returning it to
immediately-pending — otherwise a permanently-skipped job would re-claim the SAME
per-user round-robin slot every tick and starve another user's eligible job behind it.
That WHERE-clause defer only protects the SAME/immediately-next tick —
it never touches the ranking key, so once the defer window elapses the row re-enters
ranked purely on its immutable ``createdAt``: a job stuck on a bounded-forever recycle
(``gate_off``, ``budget_cap``, or any future non-progressing ``DeferReason``) then
re-earns its ORIGINAL head-of-line rank forever, starving a same-user backlog job
enqueued later (one user's permanently-gated-off job was
claimed-and-released over and over while genuinely-idle sessions for a
different project sat pending). That steady-state gap is closed: the
candidate sub-select's window ranks on ``COALESCE("nextAttemptAt", "createdAt")``
instead of raw ``createdAt`` — a never-deferred job (the overwhelming majority) still
ranks by its immutable ``createdAt`` unchanged, but a job mid-recycle ranks by its
recent ``nextAttemptAt`` instead, always within ``[now - defer_window, now]`` the
instant it re-enters the claimable set — which a genuinely idle backlog job's
``createdAt`` (at least ``memoryConsolidationIdleSec`` old, structurally more than
double any defer window) always outranks.

STALE-CLAIM RECLAIM (lease expiry): a ``claimed`` row abandoned by a dead/killed
worker (e.g. the watchdog resurrecting a stalled worker mid-``asyncio.gather``,
which cancels every in-flight item — ``CancelledError`` is a ``BaseException`` the
item's ``except Exception`` handler does not catch, so ``fail()`` is never reached and
the row would otherwise be orphaned at ``claimed`` forever) is recovered by a SEPARATE
mechanism, NOT this module's candidate sub-select: the reaper
(:func:`reclaim_stale_claimed`, invoked once per tick from ``consolidation.py`` BEFORE
``claim_batch``) issues its own ``UPDATE`` over the ``claimed`` rows a TWO-CUTOFF
staleness predicate selects: a claim whose worker is publishing progress
heartbeats into ``consolidation_job_progress`` is judged on HEARTBEAT freshness, and only
a claim with no heartbeat row at all falls back to the legacy ``"claimedAt" <=
:claim_cutoff`` lease (see :func:`reclaim_stale_claimed`). ``claim_batch``'s atomic claim
never touches a ``claimed`` row, so the two paths partition by status and can never race
the same row.

Cutoff derivation: neither cutoff is ever read raw from settings — both call
sites (the tick reaper, and the dead-letter endpoint's ``staleClaimed`` view) resolve
them through ``consolidation.effective_claim_lease_sec()`` (the legacy no-heartbeat leg,
``consolidationClaimLeaseSec``, default 900s) and
``consolidation.effective_heartbeat_cutoff_sec()`` (the heartbeat leg,
``2 * consolidationStallTimeoutSec``, default 600s), so the two consumers cannot disagree
about what is stale. The heartbeat leg is tighter than the lease because it is
answering a far better question: a live worker rearms its stall deadline and refreshes
its progress row on every completed unit of work, so 600s of silence means it stopped
advancing — whereas ``claimedAt`` age alone can only be compared against a worst-case
guess. That is also why the ``max(..., 2 * consolidationItemDeadlineMaxSec)`` floor
is gone: it existed only to keep the lease above the largest per-item wall-clock deadline
a live worker might be under, and the heartbeat now settles liveness directly. The lease
default is 900s.

Every camelCase identifier in the raw SQL is double-quoted so PostgreSQL does not fold
it to lowercase (SQLite accepts the same quoting), and ``claim_batch`` issues no read
before its UPDATE so the UPDATE takes a fresh write snapshot (no stale-snapshot skip).
"""

from __future__ import annotations

from typing import Any, Final, Literal, cast

from sqlalchemy import (
    ColumnElement,
    CursorResult,
    and_,
    case,
    delete,
    func,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.platform import clock
from ..shared.models import ConsolidationJob, ConsolidationJobProgress

# Heartbeat UPSERT: every column except the jobId PK is overwritten from
# excluded — a progress report always replaces the prior one (mirrors
# embedder_health.upsert_by_url's full-overwrite shape, never UsageStat's additive one).
_PROGRESS_UPSERT_COLS = ("claimedBy", "heartbeatAt", "phase", "units", "updatedAt")

# release()'s non-failure-skip reasons. "cancelled" (graceful worker
# shutdown mid-item) is the one NEUTRAL reason — release() leaves every deferral
# bookkeeping field untouched for it (see release()'s docstring). The other nine
# are non-failure skip points in consolidation.py (six admission-pass gate/
# budget/resolve checks, plus three digest-pass per-item digest-failure classifications —
# "summarizer_unavailable" (a gateway-class summarizer failure),
# "connection_lost" (a mid-operation DB connection loss), and
# "statement_timeout" (the memory-pool statement_timeout cancelling
# the write transaction's own statement) — all required to self-classify via
# DEFER_KIND instead of collapsing into one undifferentiated "released" bucket.
DeferReason = Literal[
    "gate_off",
    # The user's memory is HARD OFF (self off, admin off, org off or suspended, user disabled).
    # Kept distinct from "gate_off" (the Deep-memory gate): the two have different remedies, and a
    # consumer keyed on "gate_off" (the gate-health view) must not capture a user an admin merely
    # switched off.
    "user_memory_off",
    "budget_cap",
    "budget_error",
    "turn_load_error",
    "no_summarizer",
    "summarizer_unavailable",
    "connection_lost",
    "statement_timeout",
    # The item stopped making PROGRESS and was cancelled — a fault-kind
    # event, not a policy skip. Unlike "statement_timeout" (deterministic on retry,
    # hence its very tight free-defer budget) a stall is often TRANSIENT (a hung
    # upstream HTTP call), so free defers are the right shape; but each retry
    # re-spends the whole LLM digest, so the caller's budget stays tight and FIXED
    # rather than scaling with consolidationDeadLetterThreshold.
    "stalled",
    "cancelled",
]
# deliberate: the system chose to skip this tick on purpose (a policy/cap, not a
#   defect) — gate_off (memoryConsolidationEnabled=false), budget_cap (over the daily
#   digest spend cap) and user_memory_off (the user's memory is hard off) are all working
#   as designed.
# fault: something failed while trying to make progress (a lookup error, no
#   summarizer available, a gateway-class summarizer failure, a mid-operation DB
#   connection loss, a worker-side statement timeout, or an item that stopped
#   progressing at all) — the signal an admin alert should watch.
# neutral: no judgement either way — cancelled is a shutdown artifact.
DEFER_KIND: Final[dict[str, str]] = {
    "gate_off": "deliberate",
    "user_memory_off": "deliberate",
    "budget_cap": "deliberate",
    "budget_error": "fault",
    "turn_load_error": "fault",
    "no_summarizer": "fault",
    "summarizer_unavailable": "fault",
    "connection_lost": "fault",
    "statement_timeout": "fault",
    "stalled": "fault",
    "cancelled": "neutral",
}

# Claim candidate ordering: per-user round-robin, ranked by EFFECTIVE eligibility
# time — COALESCE("nextAttemptAt", "createdAt"), not raw arrival order —
# so one user's backlog can't starve others AND a job stuck on a bounded-forever
# recycle (gate_off, budget_cap, ...) can't keep re-earning its original arrival
# rank forever once its defer window elapses. A never-deferred job still ranks by
# its immutable createdAt (COALESCE falls through); a job mid-recycle ranks by its
# recent nextAttemptAt instead — closing the steady-state gap the
# same-tick-only WHERE-clause fix left open.
_CANDIDATE_CTE = """
    SELECT id FROM (
        SELECT id, ROW_NUMBER() OVER (
            PARTITION BY "userId" ORDER BY COALESCE("nextAttemptAt", "createdAt"), id
        ) AS rn
        FROM consolidation_job
        WHERE (status = 'pending' AND ("nextAttemptAt" IS NULL OR "nextAttemptAt" <= :now))
           OR (status = 'failed' AND "nextAttemptAt" <= :now)
    ) ranked
    ORDER BY rn, id
    LIMIT :lim
"""

# PostgreSQL: lock the fairly-ordered candidate ids with SKIP LOCKED so a concurrent
# claimer partitions rather than blocks. FOR UPDATE cannot sit on the windowed query,
# so it wraps a plain base-table select of the candidate ids (one extra nesting level).
_CLAIM_SQL_PG = f"""
    UPDATE consolidation_job
    SET status = 'claimed', "claimedAt" = :now, "claimedBy" = :claimed_by, "updatedAt" = :now
    WHERE id IN (
        SELECT id FROM consolidation_job
        WHERE id IN ({_CANDIDATE_CTE})
        FOR UPDATE SKIP LOCKED
    )
    RETURNING id, "userId", "sessionId", project, attempts, deferrals, "lastDeferReason"
"""

# SQLite (test engine): no SKIP LOCKED. The single atomic UPDATE + the status re-check
# in the candidate sub-select + single-writer serialization give the no-double-claim
# guarantee (see module docstring).
_CLAIM_SQL_SQLITE = f"""
    UPDATE consolidation_job
    SET status = 'claimed', "claimedAt" = :now, "claimedBy" = :claimed_by, "updatedAt" = :now
    WHERE id IN ({_CANDIDATE_CTE})
    RETURNING id, "userId", "sessionId", project, attempts, deferrals, "lastDeferReason"
"""


async def has_claimable(sm: async_sessionmaker[AsyncSession], *, now: str) -> bool:
    """True when :func:`claim_batch` would find a job at *now*. It claims nothing."""
    async with sm() as session:
        row = await session.execute(
            text(
                "SELECT 1 FROM consolidation_job WHERE "
                '(status = \'pending\' AND ("nextAttemptAt" IS NULL OR "nextAttemptAt" <= :now)) '
                "OR (status = 'failed' AND \"nextAttemptAt\" <= :now) LIMIT 1"
            ),
            {"now": now},
        )
        return row.first() is not None


async def enqueue_idle_sessions(
    sm: async_sessionmaker[AsyncSession],
    *,
    sessions: list[tuple[str, str]],
    now: str,
) -> int:
    """Insert one pending job per idle *(userId, sessionId)*; idempotent.

    ON CONFLICT (userId, sessionId): re-open ONLY a job that already finished
    (``status='done'``) — reset it to pending so a session with fresh working turns
    is re-digested. A ``pending``/``claimed``/``failed``/``dead`` job is left
    untouched (``failed`` retries on its own backoff, ``dead`` waits for admin
    requeue, ``claimed`` is in flight). Returns the number of sessions processed.
    """
    if not sessions:
        return 0
    async with sm() as session:
        insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
        for user_id, session_id in sessions:
            stmt = insert(ConsolidationJob).values(
                userId=user_id,
                sessionId=session_id,
                project=None,
                status="pending",
                attempts=0,
                nextAttemptAt=now,
                createdAt=now,
                updatedAt=now,
            )
            stmt = stmt.on_conflict_do_update(
                index_elements=[ConsolidationJob.userId, ConsolidationJob.sessionId],
                set_={
                    "status": "pending",
                    "attempts": 0,
                    "nextAttemptAt": now,
                    "updatedAt": now,
                },
                where=ConsolidationJob.status == "done",
            )
            await session.execute(stmt)
        await session.commit()
    return len(sessions)


async def claim_batch(
    sm: async_sessionmaker[AsyncSession],
    *,
    limit: int,
    now: str,
    claimed_by: str,
) -> list[dict[str, Any]]:
    """Atomically claim up to *limit* claimable jobs (round-robin fair across users).

    Returns the claimed jobs as dicts (id, userId, sessionId, project, attempts,
    deferrals, lastDeferReason). The last two travel together on purpose:
    ``deferrals`` is a per-reason CONSECUTIVE streak, so it only means anything paired
    with the reason it was counted for — a caller deriving fault backoff must compare
    ``lastDeferReason`` against the reason it is about to defer on, and treat a
    mismatch as a streak of 0.

    The select-and-update is ONE statement in ONE transaction so a concurrent claimer
    can never claim the same row (see module docstring for the per-dialect mechanism).
    A ``claimed`` row is out of scope here — orphan recovery is the SEPARATE
    reaper (:func:`reclaim_stale_claimed`), never this atomic claim.
    """
    if limit <= 0:
        return []
    async with sm() as session:
        sql = _CLAIM_SQL_PG if session.bind.dialect.name == "postgresql" else _CLAIM_SQL_SQLITE
        result = await session.execute(
            text(sql), {"now": now, "claimed_by": claimed_by, "lim": limit}
        )
        rows = [dict(row) for row in result.mappings().all()]
        await session.commit()
    return rows


async def complete(
    sm: async_sessionmaker[AsyncSession],
    job_id: int,
    *,
    project: str | None = None,
    session: AsyncSession | None = None,
) -> None:
    """Mark a claimed job done. Persists *project* (resolved at process time) when given.

    *session*: when given, the UPDATE flushes onto it and the CALLER commits —
    job completion joins the same atomic unit as the memory writes that precede it, so a
    crash between "writes committed" and "job marked done" can no longer happen and cause
    a retry to re-mine an already-written digest. When omitted (default), unchanged: its
    own session + its own commit.
    """
    values: dict[str, Any] = {
        "status": "done",
        "updatedAt": clock.now_iso(),
        # A successful digest ends any deferral streak this job was on.
        "lastDeferReason": None,
        "lastDeferAt": None,
        "lastDeferError": None,
        "deferrals": 0,
    }
    if project is not None:
        values["project"] = project
    stmt = update(ConsolidationJob).where(ConsolidationJob.id == job_id).values(**values)
    if session is not None:
        await session.execute(stmt)
        return
    async with sm() as owned:
        await owned.execute(stmt)
        await owned.commit()


async def fail(
    sm: async_sessionmaker[AsyncSession],
    job_id: int,
    error_type: str,
    *,
    backoff_base: float,
    backoff_max: float,
    dead_threshold: int,
    project: str | None = None,
) -> bool:
    """Record a processing failure: attempts++, then either dead-letter or schedule a retry.

    At ``attempts >= dead_threshold`` the job parks as ``dead`` (nextAttemptAt cleared —
    it waits for admin requeue); otherwise it becomes ``failed`` with
    ``nextAttemptAt = now + min(backoff_base * 2**attempts, backoff_max)`` (exponential
    backoff). ``lastError`` stores *error_type* — the exception TYPE name only, never a
    raw message (no credential surface). Only the worker holding the claim calls this, so
    the count is stable; the read and the write use SEPARATE short transactions (never a
    read snapshot held across the write) so the write is a fresh single UPDATE — robust
    under SQLite single-writer contention as well as Postgres.

    Only a ``claimed`` job changes. A job that its digest transaction already marked ``done``
    stays done, also when a deadline or a cancel ends the item after that commit.

    Returns True iff THIS call transitioned the job to ``dead`` (False otherwise, including
    the no-op for a job that is missing or not claimed) — the caller's signal to best-effort
    dead-letter notify.
    """
    async with sm() as read_session:
        current = await read_session.scalar(
            select(ConsolidationJob.attempts).where(ConsolidationJob.id == job_id)
        )
    if current is None:
        return False
    attempts = current + 1
    dead = attempts >= dead_threshold
    values: dict[str, Any] = {
        "attempts": attempts,
        "lastError": error_type,
        "claimedAt": None,
        "claimedBy": None,
        "updatedAt": clock.now_iso(),
        # A counted failure is a distinct signal from a deferral — never
        # let a stale defer streak from an earlier tick linger under a failed job.
        "lastDeferReason": None,
        "lastDeferAt": None,
        "lastDeferError": None,
        "deferrals": 0,
    }
    if dead:
        values["status"] = "dead"
        values["nextAttemptAt"] = None
    else:
        values["status"] = "failed"
        values["nextAttemptAt"] = clock.iso_after_seconds(
            min(backoff_base * (2**attempts), backoff_max)
        )
    if project is not None:
        values["project"] = project
    async with sm() as session:
        result = await session.execute(
            update(ConsolidationJob)
            .where(ConsolidationJob.id == job_id, ConsolidationJob.status == "claimed")
            .values(**values)
        )
        await session.commit()
    return dead and (cast(CursorResult[Any], result).rowcount or 0) > 0


async def release(
    sm: async_sessionmaker[AsyncSession],
    job_id: int,
    *,
    reason: DeferReason,
    defer_sec: float | None = None,
    error_type: str | None = None,
) -> None:
    """Return a claimed job to the pending pool WITHOUT counting an attempt.

    A job in any other status does not change, so a job that is ``done`` stays done.

    Used for a non-failure skip (Deep-memory gate off, over daily budget, a
    transient gate/budget/turn-load lookup error, no summarizer available, a
    gateway-class summarizer failure, a mid-operation DB connection loss, or a
    graceful worker-shutdown cancellation) so the session is retried on a later
    tick without ever advancing toward the dead-letter threshold.

    *reason* is REQUIRED and must be a :data:`DeferReason` — the
    caller (consolidation.py) already knows which of the eight skip points it hit;
    collapsing them into one undifferentiated "released" bucket is exactly the
    visibility gap this exists to close. *error_type* is the caught exception's
    TYPE name only (never a raw message — no credential surface), passed for the
    fault-kind reasons; leave it ``None`` for a deliberate/neutral release.

    For every reason EXCEPT ``"cancelled"``, this also stamps ``lastDeferReason``/
    ``lastDeferAt``/``lastDeferError`` and bumps ``deferrals`` — reset to 1 on a
    reason change, incremented on a repeat of the SAME reason (so a caller can
    grow its own backoff as ``gateDeferSec * 2**deferrals``; this function does not
    compute that backoff itself, mirroring how ``fail()``'s caller supplies
    ``backoff_base``/``backoff_max`` rather than a final delay). That streak is
    computed IN the same UPDATE (``CASE WHEN "lastDeferReason" = :reason THEN
    deferrals + 1 ELSE 1 END``, portable to both dialects): SQL's UPDATE evaluates
    every SET expression against the row's PRE-update values, so the CASE reads the
    OLD reason even though the same statement overwrites it. A read-then-write pair
    would instead cost a second memory-pool round trip under the 5s
    ``statement_timeout``, and a failure on the read leg would abort the caller's
    whole tick with the job stranded at ``claimed`` until the reaper.
    ``"cancelled"`` is
    the one NEUTRAL reason: it leaves all four deferral fields
    COMPLETELY UNTOUCHED, not reset — a graceful shutdown is not a signal about the
    job itself, so it must never appear as a ``lastDeferReason`` value nor disturb
    an in-progress streak from before the shutdown.

    *defer_sec*, when given, also pushes ``nextAttemptAt`` to now + defer_sec (same
    mechanism as :func:`fail`'s backoff) so the claim CTE's ``nextAttemptAt`` check
    skips this row until then — the fairness fix: an unconditional
    release would let a permanently-skipped job re-claim the SAME per-user
    round-robin slot every tick and starve another user's eligible job behind it.
    ``None`` (the default — a plain release, e.g. "already consolidated") explicitly
    CLEARS ``nextAttemptAt`` to immediately-claimable rather than leaving it
    untouched, so a job reclaimed past a prior ``fail()`` backoff never keeps that
    stale future timestamp after this non-failure release. This applies regardless
    of *reason* — the two parameters are independent.
    """
    values: dict[str, Any] = {
        "status": "pending",
        "claimedAt": None,
        "claimedBy": None,
        "updatedAt": clock.now_iso(),
        "nextAttemptAt": clock.iso_after_seconds(defer_sec) if defer_sec is not None else None,
    }
    if reason != "cancelled":
        values["lastDeferReason"] = reason
        values["lastDeferAt"] = clock.now_iso()
        values["lastDeferError"] = error_type
        values["deferrals"] = case(
            (ConsolidationJob.lastDeferReason == reason, ConsolidationJob.deferrals + 1), else_=1
        )
    async with sm() as session:
        await session.execute(
            update(ConsolidationJob)
            .where(ConsolidationJob.id == job_id, ConsolidationJob.status == "claimed")
            .values(**values)
        )
        await session.commit()


async def upsert_progress(
    sm: async_sessionmaker[AsyncSession],
    job_id: int,
    *,
    claimed_by: str | None,
    phase: str | None,
    units: int,
    now: str,
) -> None:
    """UPSERT the in-flight progress heartbeat for *job_id*.

    Full overwrite on the ``jobId`` PK (``SET col = excluded.col``, not additive — the
    caller owns the unit count), so it is idempotent: the worker writes the row once at
    item start with ``units=0`` and refreshes it per completed unit of work thereafter.

    Uses its OWN short session and commits it, never the caller's write
    transaction: a heartbeat must land (and be readable by another process) while that
    transaction is still open, and must survive its rollback — a heartbeat enrolled in the
    digest transaction would be invisible exactly when the reaper needs it and would
    disappear on the failure it is meant to explain. Writing a table the digest
    transaction never touches is what makes that safe (see
    :class:`~memtrunk_memory.shared.models.ConsolidationJobProgress`).
    """
    values = {
        "jobId": job_id,
        "claimedBy": claimed_by,
        "heartbeatAt": now,
        "phase": phase,
        "units": units,
        "updatedAt": now,
    }
    async with sm() as session:
        insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
        stmt = insert(ConsolidationJobProgress).values(**values)
        stmt = stmt.on_conflict_do_update(
            index_elements=[ConsolidationJobProgress.jobId],
            set_={col: stmt.excluded[col] for col in _PROGRESS_UPSERT_COLS},
        )
        await session.execute(stmt)
        await session.commit()


def _stale_claimed_predicate(
    *, claim_cutoff_iso: str, heartbeat_cutoff_iso: str
) -> ColumnElement[bool]:
    """The ONE two-cutoff stale-claim predicate, shared by the reaper and the
    admin ``staleClaimed`` view so the two can never disagree about what is stale.

    A correlated scalar subquery on ``consolidation_job_progress`` (not a JOIN or a
    dialect-specific construct) so it renders identically on PostgreSQL and SQLite. Its
    value is NULL when the claim has no usable heartbeat — no progress row, a row with a
    NULL ``heartbeatAt``, or a row belonging to an EARLIER claim (see below) — which is why
    the no-heartbeat leg tests ``IS NULL`` rather than ``NOT EXISTS``: in every one of those
    cases this claim has published no progress, so the conservative legacy ``claimedAt``
    lease is the honest thing to judge it by.

    Scoped to the CURRENT claim by ``heartbeatAt >= claimedAt``, which is load-bearing, not
    defensive: a progress row is keyed by job and NOTHING deletes it when a claim merely
    ENDS (``complete()``, ``fail()`` and ``release()`` all leave it; only the reaper below
    and :func:`prune_progress_for_settled_jobs` remove one), so a job that was claimed,
    heartbeated, released and re-claimed still carries the previous claim's row. Judging the
    new claim by that leftover reclaims it immediately — including when its own worker never
    heartbeats at all (an old blue-green colour mid-deploy) — which hands the same session
    to a second worker while the first is still digesting it: the double-claim /
    double-spend hazard, and strictly worse than the claimedAt-only lease it replaced. The
    comparison is sound because every non-NULL ``claimedAt`` is written by ``claim_batch``
    from ``clock.now_iso()`` (every other writer NULLs it) and both columns are therefore
    fixed-width ``YYYY-MM-DDTHH:MM:SS.mmmZ``, where lexicographic order IS chronological
    order. It costs none of the intended speed-up: a heartbeat from the current claim
    necessarily postdates that claim's ``claimedAt``.

    ``claimedBy`` is deliberately NOT part of the correlation. It is diagnostic only — on
    both tables it records which instance tag held the claim (matching
    ``ConsolidationJob.claimedBy``'s own observability-only role) — and it cannot carry the
    guarantee anyway, since the same instance tag can re-claim the same job and would then
    match its own leftover row. Adding it would also make the whole heartbeat mechanism
    degrade SILENTLY to the legacy leg if a writer ever passed a tag spelled differently
    from the one ``claim_batch`` stamped; the timestamp correlation cannot fail that way.
    """
    heartbeat_at = (
        select(ConsolidationJobProgress.heartbeatAt)
        .where(
            ConsolidationJobProgress.jobId == ConsolidationJob.id,
            # Only THIS claim's heartbeat counts; a leftover row from a prior claim of the
            # same job must fall through to the legacy leg, never yank a live claim.
            ConsolidationJobProgress.heartbeatAt >= ConsolidationJob.claimedAt,
        )
        .scalar_subquery()
    )
    return and_(
        ConsolidationJob.status == "claimed",
        or_(
            heartbeat_at <= heartbeat_cutoff_iso,
            and_(heartbeat_at.is_(None), ConsolidationJob.claimedAt <= claim_cutoff_iso),
        ),
    )


async def reclaim_stale_claimed(
    sm: async_sessionmaker[AsyncSession],
    now_iso: str,
    *,
    claim_cutoff_iso: str,
    heartbeat_cutoff_iso: str,
) -> int:
    """Reclaim orphaned ``claimed`` rows back to ``pending``. Returns the rowcount.

    Backstop for a worker crash/shutdown mid-digest — only a row whose worker
    never came back updates. TWO cutoffs, because "how long has this claim existed" and
    "is the worker holding it still alive" are different questions:

    - *heartbeat_cutoff_iso* judges a claim whose worker publishes progress into
      ``consolidation_job_progress``: a FRESH heartbeat proves the worker is alive AND
      advancing, so a legitimately slow monster session (a map-reduce digest over
      thousands of turns) is never reclaimed out from under itself no matter how long it
      runs — the failure this replaces, where a worst-case wall-clock guess had to stand
      in for liveness. A STALE heartbeat means the worker stopped advancing, which is a
      much tighter and more truthful signal than the lease ever was.
    - *claim_cutoff_iso* is the legacy no-heartbeat leg, and stays exactly as conservative
      as it has always been: a claim held by an instance that never wrote a heartbeat
      (an old blue-green colour mid-deploy, or a crash before the first unit of work
      completed) is judged purely on ``claimedAt`` age, as before.

    An orphan is NOT a failure: ``attempts`` is left UNTOUCHED (unlike ``fail()``), so
    reclaiming never nudges a session toward the dead-letter threshold for an infra event.
    A SEPARATE statement from ``claim_batch``'s atomic claim — this never touches a
    ``pending``/``done``/``failed``/``dead`` row.

    Shape: SELECT the stale ids, UPDATE them, DELETE their now-meaningless progress rows,
    all in ONE session and ONE commit. The ids are read first because the progress rows to
    drop are exactly the ones reclaimed and ``UPDATE ... RETURNING`` is PostgreSQL-shaped
    (this module keeps to constructs that render on both dialects). The UPDATE re-checks
    ``status = 'claimed'`` so a claim that legitimately completed, or was re-claimed after a
    sibling instance's reaper got there first, between the SELECT and the UPDATE is neither
    yanked out of its new status nor double-counted in the returned rowcount — and the
    DELETE carries the same guard (it drops only ids that no longer hold a live claim), so
    such a row keeps the heartbeat its new claim depends on.

    Unlike :func:`list_stale_claimed` this takes no ``limit``: reclaiming every orphan it
    finds is the point, and the reaper is the only thing that clears them. The working set
    is normally bounded by ``consolidationMaxConcurrency`` live claims, but that is a
    steady-state statement, not a guarantee — orphans ACCUMULATE while the reaper is failing
    or the process is down, so a backlog above the admin view's 100-row cap is reachable,
    and the two consumers then agree on what is stale while differing in how much of it they
    report.
    """
    async with sm() as session:
        stale = _stale_claimed_predicate(
            claim_cutoff_iso=claim_cutoff_iso, heartbeat_cutoff_iso=heartbeat_cutoff_iso
        )
        job_ids = list((await session.scalars(select(ConsolidationJob.id).where(stale))).all())
        if not job_ids:
            return 0
        result = await session.execute(
            update(ConsolidationJob)
            .where(ConsolidationJob.id.in_(job_ids), ConsolidationJob.status == "claimed")
            .values(status="pending", claimedAt=None, claimedBy=None, updatedAt=now_iso)
        )
        await session.execute(
            delete(ConsolidationJobProgress).where(
                ConsolidationJobProgress.jobId.in_(job_ids),
                ConsolidationJobProgress.jobId.not_in(
                    select(ConsolidationJob.id).where(ConsolidationJob.status == "claimed")
                ),
            )
        )
        await session.commit()
    return cast(CursorResult[Any], result).rowcount or 0


async def release_claimed_by(
    sm: async_sessionmaker[AsyncSession], claimed_by: str, *, now_iso: str
) -> int:
    """Return every row that *claimed_by* still holds to ``pending``. Returns the rowcount.

    A process that stops mid-tick has claimed rows it never started. Their lease would keep them
    out of the queue for the whole claim window, so the process hands them back itself. Like the
    reaper, this leaves ``attempts`` alone, and it never touches a row that another claimer holds.
    """
    held = (ConsolidationJob.status == "claimed", ConsolidationJob.claimedBy == claimed_by)
    async with sm() as session:
        job_ids = list((await session.scalars(select(ConsolidationJob.id).where(*held))).all())
        if not job_ids:
            return 0
        result = await session.execute(
            update(ConsolidationJob)
            .where(ConsolidationJob.id.in_(job_ids), *held)
            .values(status="pending", claimedAt=None, claimedBy=None, updatedAt=now_iso)
        )
        await session.execute(
            delete(ConsolidationJobProgress).where(ConsolidationJobProgress.jobId.in_(job_ids))
        )
        await session.commit()
    return cast(CursorResult[Any], result).rowcount or 0


async def prune_progress_for_settled_jobs(sm: async_sessionmaker[AsyncSession]) -> int:
    """DELETE progress rows whose job is gone or no longer ``claimed``. Returns the rowcount.

    The garbage collector for the heartbeat table: only an in-flight claim should
    own a row, but a process killed between "digest done" and its own cleanup leaves one
    behind, and a stale row would then answer the reaper's freshness question for a claim
    that no longer exists. ``jobId NOT IN (SELECT id ... WHERE status = 'claimed')`` is
    NULL-safe here because ``consolidation_job.id`` is a NOT NULL primary key, and an empty
    inner set correctly deletes everything (nothing is claimed, so no heartbeat is live).
    """
    claimed_ids = select(ConsolidationJob.id).where(ConsolidationJob.status == "claimed")
    async with sm() as session:
        result = await session.execute(
            delete(ConsolidationJobProgress).where(
                ConsolidationJobProgress.jobId.not_in(claimed_ids)
            )
        )
        await session.commit()
    return cast(CursorResult[Any], result).rowcount or 0


async def list_dead(
    sm: async_sessionmaker[AsyncSession], *, limit: int = 100
) -> list[dict[str, Any]]:
    """Dead-lettered jobs, newest-updated first (admin dead-letter view).

    Returns only routing metadata (never content): id, userId, sessionId, project,
    attempts, lastError (exception TYPE name), and the claim/timestamp fields.
    """
    stmt = (
        select(ConsolidationJob)
        .where(ConsolidationJob.status == "dead")
        .order_by(ConsolidationJob.updatedAt.desc(), ConsolidationJob.id.desc())
        .limit(limit)
    )
    async with sm() as session:
        rows = list((await session.scalars(stmt)).all())
    return [
        {
            "id": r.id,
            "userId": r.userId,
            "sessionId": r.sessionId,
            "project": r.project,
            "attempts": r.attempts,
            "lastError": r.lastError,
            "claimedBy": r.claimedBy,
            "createdAt": r.createdAt,
            "updatedAt": r.updatedAt,
        }
        for r in rows
    ]


async def list_stale_claimed(
    sm: async_sessionmaker[AsyncSession],
    *,
    claim_cutoff_iso: str,
    heartbeat_cutoff_iso: str,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Orphaned ``claimed`` jobs the reaper would reclaim, newest-updated first.

    Admin dead-letter-adjacent visibility for a stuck claim in the window before the
    reaper's next tick reclaims it. Same row shape (and same content-free guarantee) as
    ``list_dead``. Takes the SAME two cutoffs as :func:`reclaim_stale_claimed` and applies
    the SAME predicate via :func:`_stale_claimed_predicate` — an admin view that judged
    staleness by its own rule would report claims the reaper leaves alone (or miss the ones
    it takes), which is worse than no view at all.
    """
    stmt = (
        select(ConsolidationJob)
        .where(
            _stale_claimed_predicate(
                claim_cutoff_iso=claim_cutoff_iso, heartbeat_cutoff_iso=heartbeat_cutoff_iso
            )
        )
        .order_by(ConsolidationJob.updatedAt.desc(), ConsolidationJob.id.desc())
        .limit(limit)
    )
    async with sm() as session:
        rows = list((await session.scalars(stmt)).all())
    return [
        {
            "id": r.id,
            "userId": r.userId,
            "sessionId": r.sessionId,
            "project": r.project,
            "attempts": r.attempts,
            "lastError": r.lastError,
            "claimedBy": r.claimedBy,
            "createdAt": r.createdAt,
            "updatedAt": r.updatedAt,
        }
        for r in rows
    ]


async def requeue(sm: async_sessionmaker[AsyncSession], job_id: int) -> bool:
    """Requeue a dead-lettered job (dead -> pending, attempts -> 0). Returns whether a
    dead row was actually requeued (False if the id is absent or not dead)."""
    async with sm() as session:
        result = await session.execute(
            update(ConsolidationJob)
            .where(ConsolidationJob.id == job_id, ConsolidationJob.status == "dead")
            .values(
                status="pending",
                attempts=0,
                nextAttemptAt=clock.now_iso(),
                lastError=None,
                claimedAt=None,
                claimedBy=None,
                updatedAt=clock.now_iso(),
            )
        )
        await session.commit()
    return (cast(CursorResult[Any], result).rowcount or 0) > 0


async def status_counts(sm: async_sessionmaker[AsyncSession]) -> dict[str, int]:
    """status -> row count across the whole queue (dead-letter view summary)."""
    stmt = select(ConsolidationJob.status, func.count()).group_by(ConsolidationJob.status)
    async with sm() as session:
        rows = (await session.execute(stmt)).all()
    return {status: count for status, count in rows}


async def consolidation_gate_health(sm: async_sessionmaker[AsyncSession]) -> dict[str, Any]:
    """Per-reason deferral counts + staleness signal across currently-PENDING jobs.
    Unlike :func:`status_counts`, this only looks at ``pending`` rows
    still carrying a ``lastDeferReason`` — i.e. a job stuck behind a gate/budget/
    fault skip right now, not every row ever deferred historically (``complete()``/
    ``fail()`` clear the three defer fields, so a completed or dead-lettered job
    never shows up here). ``"cancelled"`` never appears (release() never sets it).

    Returns ``{"byReason": {reason: {"count", "kind", "oldestDeferAt", "lastError"}},
    "oldestPendingCreatedAt": iso|None}``. ``kind`` is looked up from
    :data:`DEFER_KIND` (falling back to ``"fault"`` for a reason this build doesn't
    recognise, e.g. mid-deploy skew across blue-green colours). Three SELECTs in one
    session (mirrors ``embedder_health_view``'s multi-query-one-session shape) —
    this is a low-traffic settings-page read, not a hot path.
    """
    # Newest lastDeferError per reason, picked in SQL (ROW_NUMBER, as in
    # _CANDIDATE_CTE — portable, unlike PostgreSQL-only DISTINCT ON) so the query
    # returns one row per reason instead of every pending deferred row.
    ranked_errors = (
        select(
            ConsolidationJob.lastDeferReason.label("reason"),
            ConsolidationJob.lastDeferError.label("error"),
            func.row_number()
            .over(
                partition_by=ConsolidationJob.lastDeferReason,
                order_by=ConsolidationJob.lastDeferAt.desc(),
            )
            .label("rn"),
        )
        .where(
            ConsolidationJob.status == "pending",
            ConsolidationJob.lastDeferReason.is_not(None),
        )
        .subquery()
    )
    async with sm() as session:
        by_reason_rows = (
            await session.execute(
                select(
                    ConsolidationJob.lastDeferReason,
                    func.count(),
                    func.min(ConsolidationJob.lastDeferAt),
                )
                .where(
                    ConsolidationJob.status == "pending",
                    ConsolidationJob.lastDeferReason.is_not(None),
                )
                .group_by(ConsolidationJob.lastDeferReason)
            )
        ).all()
        error_rows = (
            await session.execute(
                select(ranked_errors.c.reason, ranked_errors.c.error).where(ranked_errors.c.rn == 1)
            )
        ).all()
        oldest_pending = await session.scalar(
            select(func.min(ConsolidationJob.createdAt)).where(ConsolidationJob.status == "pending")
        )
    last_error_by_reason: dict[str, str | None] = {reason: error for reason, error in error_rows}
    by_reason = {
        reason: {
            "count": count,
            "kind": DEFER_KIND.get(reason, "fault"),
            "oldestDeferAt": oldest_defer_at,
            "lastError": last_error_by_reason.get(reason),
        }
        for reason, count, oldest_defer_at in by_reason_rows
    }
    return {"byReason": by_reason, "oldestPendingCreatedAt": oldest_pending}


__all__ = [
    "enqueue_idle_sessions",
    "claim_batch",
    "complete",
    "fail",
    "release",
    "upsert_progress",
    "reclaim_stale_claimed",
    "prune_progress_for_settled_jobs",
    "list_dead",
    "list_stale_claimed",
    "requeue",
    "status_counts",
    "consolidation_gate_health",
    "DEFER_KIND",
]
