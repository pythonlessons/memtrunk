"""Memory tables: session memory and chunks, knowledge graph, injections, labels, jobs."""

from __future__ import annotations

from typing import Any, Final

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    event,
    false,
    text,
)
from sqlalchemy.engine import Connection
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from .platform.vector_type import VECTOR_DIM, Vector


class MemoryBase(DeclarativeBase):
    """Declarative base of memory's own schema: its own ``MetaData``, never the host's."""


# The closed set of memory tiers. Raw captured turns enter as
# 'working'; consolidation promotes/derives the rest; 'knowledge' is authored docs.
MEMORY_TIERS = ("working", "episodic", "semantic", "procedural", "knowledge", "agent_reported")

# The tier of a restatement: what another session said about a stored fact, closed behind it. It
# is not in MEMORY_TIERS, so no search, sweep or decay reads it. See repositories/restatement.py.
MEMORY_RESTATED_TIER: Final = "restated"

# Stand-in agent id for an imported transcript line marked `isSidechain: true`. The
# transcript records no agent id, but classify_origin only asks WHETHER one exists, so any
# non-empty value reproduces the live ("agent", "subagent") class that withholds the turn
# from consolidation. One constant cannot separate a session's distinct subagent
# runs, so the agent-report selection treats these rows as unreconstructable.
IMPORTED_SIDECHAIN_AGENT_ID: Final = "imported-sidechain"

# The closed set of originClass values — WHO authored a row: 'owner' the human principal,
# 'agent' a model, 'untrusted' a request that established no provenance. Written by
# the host's classify_origin from request-level facts and NEVER read out
# of the content, which scopes the guarantee precisely: the CLASSIFIED CONTENT CANNOT
# INFLUENCE ITS OWN CLASS. It is NOT a guarantee against a hostile HTTP client — the role
# comes from the message's structural position in the request body, agentId/parentAgentId
# from x-claude-code-agent-id / -parent-agent-id headers, but sessionId falls back to the
# request body's own metadata.sessionId (the host's attribution parser), so a
# client setting either can present as 'owner'. NULL = captured before the column existed.
MEMORY_ORIGIN_CLASSES = ("owner", "agent", "untrusted")

# The closed set of sessionKind values — whether a human was in the loop for the request
# that produced the row. 'subagent' is the class that semantic-tier debris from
# subagent self-narration traced to; 'unknown' is a request that carried
# no session evidence at all.
MEMORY_SESSION_KINDS = ("interactive", "subagent", "unknown")

# The subset of the two domains above that POSITIVELY disqualifies a captured turn.
# Two readers that MUST agree, which is why the values live here and not in either of them:
# memory/ingestion/consolidation._origin_promotable withholds such a turn from consolidation,
# and memory/repositories/session_memory._expiry_clause exempts it from digest-gated expiry —
# a withheld turn never reaches the summarizer, so its session may hold no digest at all and
# requiring one to expire would make the very debris this design declines to promote the only
# working turn immune to retention. NULL is deliberately absent from both sets: it means
# "not recorded", so neither reader may act on it (see _origin_promotable).
MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES = frozenset({"untrusted"})

MEMORY_NON_PROMOTABLE_SESSION_KINDS = frozenset({"subagent"})

# The closed set of session_memory.role values — the ROW CLASS of a memory, which
# `tier` cannot express: consolidation relabels the turns it distils
# working -> 'episodic', the same tier as the digest it writes, so only `role`
# separates a derived row from the verbatim turns behind it. Every writer:
# 'user'/'assistant' are copied from memory_capture_turn.role by memory/ingestion/enrichment.py;
# 'summary'/'fact'/'procedure' are written by memory/ingestion/consolidation.py; 'doc' by
# memory/ingestion/doc_sync.py. A new row class MUST be added here or it silently
# escapes recall's roles filter.
MEMORY_ROLES = ("user", "assistant", "summary", "fact", "procedure", "doc", "agent_reported")


class MemoryRecallStat(MemoryBase):
    """Per-(day, user, project, metric, key) memory-recall-quality aggregate.

    MemTrunk memory retrieval-quality
    observability feature. Persists ONLY numeric/
    categorical summary counts derived from each recall — never recalled content
    (a leak-free constraint). ``bucket`` is a daily UTC date string
    ("YYYY-MM-DD"), mirroring ToolUsageStat. ``project`` uses the empty-string
    sentinel for "no project" (mirrors UsageStat.key's "" sentinel for "allTime")
    since a nullable column cannot sit in a composite primary key; the repository
    translates None <-> "" at its API boundary. ``metric`` distinguishes the
    dimension being counted (scoreBand | confidence | tier | outcome); ``key`` is the
    dimension value within that metric — a decile index "0".."9" for scoreBand
    (bucketing sigmoid(max rerank logit) into deciles), "low" or "ok" for confidence
    (the recall's top relevance against the floor in force when it was recorded), a
    tier name (working/episodic/semantic) for tier, or injected/empty/unscored/abstained
    for outcome
    (all four are written today — the abstain gate records "abstained" whenever it
    suppresses a sub-floor recall). The repo upserts via ON CONFLICT DO UPDATE
    count = count + excluded.count, mirroring ToolUsageStat.
    """

    __tablename__ = "memory_recall_stat"
    __table_args__ = (Index("ix_memory_recall_stat_userId_bucket", "userId", "bucket"),)

    bucket: Mapped[str] = mapped_column(String, primary_key=True)  # "YYYY-MM-DD" (UTC)
    userId: Mapped[str] = mapped_column(String, primary_key=True)
    project: Mapped[str] = mapped_column(String, primary_key=True)  # sentinel "" = no project
    metric: Mapped[str] = mapped_column(String, primary_key=True)  # dimension name
    key: Mapped[str] = mapped_column(String, primary_key=True)  # dimension value within metric
    count: Mapped[int] = mapped_column(BigInteger, default=0)


class MemoryRecallTotal(MemoryBase):
    """The monotonic recall totals of one user: the denominator behind the probable-miss count.

    One row for each user. ``totalRecalls`` counts every recall that ran the recall pipeline.
    ``totalProbableMisses`` counts every probable retrieval miss. ``since`` is the time when the
    first process wrote a count for the user, and no later write moves it. Each service process
    adds its counts with one ``INSERT ... ON CONFLICT DO UPDATE`` upsert at a fixed interval, so
    concurrent processes never lose a count. The row holds only counts and a timestamp, never a
    query, a project or a memory id. Additive and expand-safe for blue-green.
    """

    __tablename__ = "memory_recall_total"

    userId: Mapped[str] = mapped_column(String, primary_key=True)
    totalRecalls: Mapped[int] = mapped_column(
        BigInteger, nullable=False, default=0, server_default="0"
    )
    totalProbableMisses: Mapped[int] = mapped_column(
        BigInteger, nullable=False, default=0, server_default="0"
    )
    since: Mapped[str] = mapped_column(String, nullable=False)  # ISO (clock.now_iso())
    updatedAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO (clock.now_iso())


class MemoryLabelStat(MemoryBase):
    """CUMULATIVE per-(scope, recalling user, label) memory outcome-label aggregate.

    MemTrunk memory outcome-learning store.
    Modelled on MemoryRecallStat MINUS its UTC-day bucket: that bucket is exactly what
    makes memory_recall_stat unbounded in time, and this table's entire purpose is to be
    cumulative. Carries ONLY ids, counts and enums — never recalled content, never query
    text, never rendered block text (a leak-free constraint).

    THIS TABLE HAS NO RETENTION SWEEPER, DELIBERATELY, AND ADDING ONE DESTROYS THE
    DATASET IT EXISTS TO HOLD. Every other append-only table in this schema has a
    sweeper, so the omission reads as an oversight; it is the point.
    ``memoryInjectionEventRetentionDays`` defaults to 30
    and MemoryInjectionEventSweeper enforces it, so a
    label written per-EVENT dies with its event, which caps the labelled set at
    the events the retention window holds. This table exists
    to escape that cap; a sweeper would reintroduce it. Orphan cleanup happens at the
    memory-DELETE seams instead (the project delete via
    memory/repositories/label_stat.py, and purge._PURGE_MODELS for a user erasure), and
    rows orphaned by an EXPIRY sweep are an accepted, documented limitation —
    deliberately not chased, since an expired memory's accumulated outcome counts still
    inform the coarse scopes they were folded into.

    Growth is bounded by CORPUS SIZE, not by traffic: scopeKind='memory' keys on a
    session_memory id, so the worst case is three label rows per session_memory row
    for a single reader — ids/counts/enums only, no vectors, no
    text. The coarse scopeKinds are bounded by their own small value sets.

    ``scopeKey`` uses the empty-string sentinel for a NULL project, exactly as
    MemoryRecallStat.project does, since a nullable column cannot sit in a composite
    primary key. ``userId`` is the RECALLING user, never the memory's owner, because
    sharing makes the two differ, and it is the reader's own outcome being learned.
    """

    __tablename__ = "memory_label_stat"
    __table_args__ = (Index("ix_memory_label_stat_userId_scopeKind", "userId", "scopeKind"),)

    # memory | knowledgeType | tier | ageBucket | project
    scopeKind: Mapped[str] = mapped_column(String, primary_key=True)
    # memory id as text, or the type/tier/bucket/project value; sentinel "" = no project
    scopeKey: Mapped[str] = mapped_column(String, primary_key=True)
    userId: Mapped[str] = mapped_column(String, primary_key=True)  # the RECALLING user
    # attributed | neutral | unscored  (there is no rejected label).
    # Plain String, in the PK, with no enum and no CHECK on either dialect: a new label
    # value mints new ROWS in the existing key space, which is why "unscored" needed no
    # migration. "unscored" is a rendered row the detector could not
    # look at, kept OUT of the measurable base attributionRate divides by (label_stat.py).
    label: Mapped[str] = mapped_column(String, primary_key=True)
    count: Mapped[int] = mapped_column(BigInteger, default=0)
    lastSeenAt: Mapped[str] = mapped_column(String)  # ISO of the most recent increment


class MemoryInjectionEvent(MemoryBase):
    """Append-only, content-free record of one memory recall/injection decision
    (memory-injection-quality instrument).

    MemTrunk memory retrieval-quality
    instrument. Modelled on ToolEvent (append-only-per-event precedent) but lives on
    the MEMORY pool like SessionContent/SessionMemory. Written unconditionally
    from the same fire-and-forget closure that already writes MemoryRecallStat
    (memory/injection/recall_injection.py::_persist_recall_summary), covering all four
    outcomes ("injected" | "empty" | "abstained" | "unscored" — the same taxonomy
    MemoryRecallStat uses, so the two tables reconcile). A fifth outcome, "seeded", marks a
    subagent that copied its parent ledger and ran no recall. It holds counts only, has no
    MemoryRecallStat row, and no scorer, judge or history reader selects it.

    Carries ONLY ids, counts, and enums — never recalled content, never query text,
    never rendered block text (a leak-free constraint). ``candidateIds`` /
    ``candidateScores`` / ``candidateDenseScores`` are parallel compact arrays over the
    rows recall() returned for this call (``candidateDenseScores`` carries JSON null at
    an index whose row had no dense-leg hit); ``renderedIds`` is the strict subset of
    ``candidateIds`` that actually reached the char-budget-bounded
    ``<recalled_memory>`` block (memory/injection/injection.py::
    build_recalled_memory_block_with_ids recovers this — the plain char-budget packer
    discards it once truncation kicks in). ``poolIds`` is the broader PRE-rank fused
    candidate pool (ids only, fused rank order, recall.py's ``_recall_candidates``,
    captured via its ``pool_out`` out-parameter) — an EARLIER pipeline stage than
    ``candidateIds``, so it may include ids that never reached ``candidateIds`` at all.
    ``configFingerprint`` is a compact string snapshot (recall k / injection char
    budget / reranker provider / abstain-enabled / low-confidence floor) so later
    analysis can bucket a row by the config that produced it, without a join.

    ``correlationId`` is the same request-scoped id SessionContent.correlationId
    carries (the join key — see that column's docstring); ``sessionId`` /
    ``agentId`` / ``parentAgentId`` come from the SAME RequestAttribution fields
    SessionContent records for the same turn (header-derived, body-metadata
    fallback — the host's attribution parser), not from any body-only
    session id, so the join holds for a header-only client too.

    ``signalsAt`` is the outcome scorer's idempotence watermark for the
    memory_injection_signal rows it wrote for this event: nullable with no default, so
    every row written before the scorer existed, and every row it has not reached, reads
    as unscored and a re-run over an overlapping window is a no-op. A join miss also
    stamps it — an event with no captured assistant turn can never acquire one later, so
    leaving it unstamped would rescan it forever.

    There is deliberately no ``rejected`` column. One was built and then removed: the
    rejection detector fired on prompt-injection defense that merely *cited* the
    recalled block, which is not a memory-outcome rejection — so the instrument ships
    attribution only, per its own pre-registered kill criterion.
    """

    __tablename__ = "memory_injection_event"
    __table_args__ = (
        Index("ix_memory_injection_event_userId_ts", "userId", "ts"),
        Index("ix_memory_injection_event_ts", "ts"),
        Index("ix_memory_injection_event_sessionId", "sessionId"),
        Index("ix_memory_injection_event_correlationId", "correlationId"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[str] = mapped_column(String)  # ISO timestamp (store.now_iso())
    correlationId: Mapped[str | None] = mapped_column(String, nullable=True)
    userId: Mapped[str] = mapped_column(String)
    sessionId: Mapped[str | None] = mapped_column(String, nullable=True)
    agentId: Mapped[str | None] = mapped_column(String, nullable=True)
    parentAgentId: Mapped[str | None] = mapped_column(String, nullable=True)
    project: Mapped[str | None] = mapped_column(String, nullable=True)  # full workspace path
    # injected | empty | abstained | unscored | seeded
    outcome: Mapped[str] = mapped_column(String)
    topRelevance: Mapped[float | None] = mapped_column(Float, nullable=True)
    rowCount: Mapped[int] = mapped_column(Integer, default=0)
    injectedChars: Mapped[int] = mapped_column(Integer, default=0)
    candidateIds: Mapped[list] = mapped_column(JSON, default=list)
    candidateScores: Mapped[list] = mapped_column(JSON, default=list)
    candidateDenseScores: Mapped[list] = mapped_column(JSON, default=list)
    renderedIds: Mapped[list] = mapped_column(JSON, default=list)
    poolIds: Mapped[list] = mapped_column(JSON, default=list)
    configFingerprint: Mapped[str | None] = mapped_column(String, nullable=True)
    # ISO watermark — set once the scorer has emitted this event's memory_injection_signal
    # rows, so a re-run over an overlapping window is a no-op instead of a double-count.
    signalsAt: Mapped[str | None] = mapped_column(String, nullable=True)
    # Outcome instrument v2. All four NULL on every legacy event, which therefore
    # keeps its v1 scoring rules for good. ``renderedChars`` is parallel to ``renderedIds``
    # (kept-content length per rendered row) and ``scorerVersion`` = 2 only on events recorded
    # while the writer gate was on; ``replySource`` is stamped by the v2 scorer when it
    # scores the event. Lengths bound exposure, they are NOT a content snapshot.
    renderedChars: Mapped[list | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    scorerVersion: Mapped[int | None] = mapped_column(Integer, nullable=True)
    replySource: Mapped[str | None] = mapped_column(String, nullable=True)
    candidateFeatures: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    selectorExperiment: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # The in-block near-duplicate drop of this delivery: ids, cosines and counts only, or a closed
    # skip reason. NULL on every event recorded while the drop was off or had fewer than two rows.
    inblockDedup: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # The subagent recall arm that served a request with an agent id: "seed", "own", "ab:seed" or
    # "ab:own". ``recallOrigin`` is "seed" for a ledger copy and "own" for a recall the child ran
    # itself. Both are NULL on every request without an agent id and on every older row.
    subagentRecallMode: Mapped[str | None] = mapped_column(String(16), nullable=True)
    recallOrigin: Mapped[str | None] = mapped_column(String(8), nullable=True)


class MemoryInjectionQuery(MemoryBase):
    """The recall query text one injection event actually used.

    USER CONTENT, kept apart from the content-free MemoryInjectionEvent so that table's
    leak-free guarantee stays intact. Written only past the session-content consent chain,
    secret-scrubbed and tail-capped: ``text`` is the capped tail, ``chars`` and ``sha256``
    describe the FULL scrubbed text, ``truncated`` says whether they differ. ``rawChars`` is
    the length of the request text before query construction, ``capChars`` the live
    ``memoryQueryMaxChars`` the construction applied, ``version`` the record layout.

    ``project`` is the REQUEST's project and ``sessionId`` the attribution session id. The
    event's effective project is None under cross-project recall, which would key the row
    ``(none)`` and let the text survive a project delete or session removal in the project it
    was typed in. No foreign keys (schema-wide
    convention): ``eventId`` is MemoryInjectionEvent.id, written in the same transaction.
    """

    __tablename__ = "memory_injection_query"
    __table_args__ = (
        Index("ix_memory_injection_query_eventId", "eventId"),
        Index("ix_memory_injection_query_userId_createdAt", "userId", "createdAt"),
        Index("ix_memory_injection_query_sessionId", "sessionId"),
        Index("ix_memory_injection_query_project", "project"),
        Index("ix_memory_injection_query_correlationId", "correlationId"),
        Index("ix_memory_injection_query_createdAt", "createdAt"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    eventId: Mapped[int] = mapped_column(Integer, nullable=False)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    sessionId: Mapped[str | None] = mapped_column(String, nullable=True)
    project: Mapped[str | None] = mapped_column(String, nullable=True)
    correlationId: Mapped[str | None] = mapped_column(String, nullable=True)
    createdAt: Mapped[str] = mapped_column(String, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    chars: Mapped[int] = mapped_column(Integer, nullable=False)
    rawChars: Mapped[int] = mapped_column(Integer, nullable=False)
    capChars: Mapped[int] = mapped_column(Integer, nullable=False)
    truncated: Mapped[bool] = mapped_column(Boolean, nullable=False)
    sha256: Mapped[str] = mapped_column(String, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    path: Mapped[str] = mapped_column(String, nullable=False)
    questionType: Mapped[str | None] = mapped_column(String, nullable=True)
    multiHop: Mapped[bool] = mapped_column(Boolean, nullable=False)
    timeWindow: Mapped[bool] = mapped_column(Boolean, nullable=False)


class MemoryInjectionSignal(MemoryBase):
    """Per-(injection event, recalled memory) attribution detail — the scorer's scratch.

    MemTrunk memory outcome-learning instrument.
    One row per memory examined for one MemoryInjectionEvent: whether the reply attributed
    that memory (``attributed``) and which detector decided (``method``). Carries ONLY
    ids, a boolean and a detector enum — never recalled content, never query text, never
    reply text (a leak-free constraint).

    RETENTION IS THE EXACT OPPOSITE OF MemoryLabelStat's: this is per-event analysis
    scratch and MUST NOT outlive its event. memory/repositories/injection_event.delete_old
    deletes the signal rows for the event ids it deletes, in the same batch, so
    ``memoryInjectionEventRetentionDays`` governs these rows too. The AGGREGATE store
    (memory_label_stat) is what survives the sweep, and it is a separate table by design —
    that separation IS the mechanism, not a duplication of it.

    ``eventId`` is MemoryInjectionEvent.id (Integer, matching it — not BigInteger) and
    ``memoryId`` is SessionMemory.id, both bare columns: this schema carries ZERO foreign
    keys (schema-wide convention — see MemoryConcept, SessionContent, RequestLog), so
    neither is enforced or cascaded by the database. There is deliberately no userId — a
    row is reachable only through its event, never scoped directly by user. That is why
    memory/repositories/purge._scope reaches it through the owner's events, and why the
    purge drains it before them.
    """

    __tablename__ = "memory_injection_signal"
    __table_args__ = (Index("ix_memory_injection_signal_eventId", "eventId"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    eventId: Mapped[int] = mapped_column(Integer)  # MemoryInjectionEvent.id
    memoryId: Mapped[int] = mapped_column(Integer)  # SessionMemory.id
    attributed: Mapped[bool] = mapped_column(Boolean, default=False)
    method: Mapped[str] = mapped_column(String)  # which detector decided `attributed`
    # v2 only: the detector method of the same-user, different-session placebo reply scored
    # against this same memory text. NULL = no eligible placebo (absent, not negative).
    placeboMethod: Mapped[str | None] = mapped_column(String, nullable=True)


class MemoryAgentReport(MemoryBase):
    """Content-free attribution for a generated subagent report, never authorization."""

    __tablename__ = "memory_agent_report"
    __table_args__ = (
        Index("uq_memory_agent_report_owner_memory", "userId", "memoryId", unique=True),
        Index("uq_memory_agent_report_owner_attempt", "userId", "attemptFenceId", unique=True),
        Index("ix_memory_agent_report_owner_session", "userId", "sessionId"),
        Index("ix_memory_agent_report_owner_project", "userId", "project"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    memoryId: Mapped[int] = mapped_column(Integer, nullable=False)
    sessionId: Mapped[str] = mapped_column(String, nullable=False)
    project: Mapped[str] = mapped_column(String, nullable=False)
    agentId: Mapped[str] = mapped_column(String, nullable=False)
    agentType: Mapped[str | None] = mapped_column(String(80), nullable=True)
    selectionVersion: Mapped[str] = mapped_column(String(80), nullable=False)
    promptVersion: Mapped[str] = mapped_column(String(80), nullable=False)
    resolvedProvider: Mapped[str] = mapped_column(String(80), nullable=False)
    resolvedModel: Mapped[str] = mapped_column(String(160), nullable=False)
    candidateId: Mapped[str] = mapped_column(String, nullable=False)
    consentAt: Mapped[str] = mapped_column(String, nullable=False)
    attemptFenceId: Mapped[int] = mapped_column(Integer, nullable=False)
    createdAt: Mapped[str] = mapped_column(String, nullable=False)


class MemoryUsefulnessJudgement(MemoryBase):
    """Decision and frozen per-feature replay matrix."""

    __tablename__ = "memory_usefulness_judgement"
    __table_args__ = (
        UniqueConstraint(
            "eventId", "judgeVersion", name="uq_memory_usefulness_judgement_eventId_judgeVersion"
        ),
        Index("ix_memory_usefulness_judgement_userId_judgedAt", "userId", "judgedAt"),
        Index("ix_memory_usefulness_judgement_userId_sessionId", "userId", "sessionId"),
        Index("ix_memory_usefulness_judgement_judgedAt", "judgedAt"),
        CheckConstraint(
            '"blockEffect" IS NULL OR "blockEffect" IN '
            "('helped', 'no_effect', 'drift', 'unknown')",
            name="ck_memory_usefulness_judgement_blockEffect",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    userId: Mapped[str] = mapped_column(String)
    eventId: Mapped[int] = mapped_column(Integer)
    eventTs: Mapped[str] = mapped_column(String, default="", server_default="")
    judgedAt: Mapped[str] = mapped_column(String)
    hook: Mapped[str | None] = mapped_column(String, nullable=True)
    status: Mapped[str] = mapped_column(String)
    eventOutcome: Mapped[str | None] = mapped_column(String, nullable=True)
    scorerVersion: Mapped[int | None] = mapped_column(Integer, nullable=True)
    taxonomyVersion: Mapped[int] = mapped_column(Integer)
    judgeKind: Mapped[str | None] = mapped_column(String, nullable=True)
    judgeVersion: Mapped[str] = mapped_column(String)
    sessionId: Mapped[str | None] = mapped_column(String, nullable=True)
    agentId: Mapped[str | None] = mapped_column(String, nullable=True)
    project: Mapped[str | None] = mapped_column(String, nullable=True)
    judgePromptVersion: Mapped[str | None] = mapped_column(String, nullable=True)
    judgeModel: Mapped[str | None] = mapped_column(String, nullable=True)
    judgeOutputMode: Mapped[str | None] = mapped_column(String, nullable=True)
    windowClosedBy: Mapped[str | None] = mapped_column(String, nullable=True)
    placeboKind: Mapped[str | None] = mapped_column(String, nullable=True)
    configFingerprint: Mapped[str | None] = mapped_column(String, nullable=True)
    sampleRate: Mapped[float] = mapped_column(Float, default=1.0, server_default="1.0")
    inclusionProb: Mapped[float | None] = mapped_column(Float, nullable=True)
    costUsd: Mapped[float | None] = mapped_column(Float, nullable=True)
    topRelevance: Mapped[float | None] = mapped_column(Float, nullable=True)
    sessionOrdinal: Mapped[int | None] = mapped_column(Integer, nullable=True)
    requestChars: Mapped[int | None] = mapped_column(Integer, nullable=True)
    replyChars: Mapped[int | None] = mapped_column(Integer, nullable=True)
    followupTurns: Mapped[int | None] = mapped_column(Integer, nullable=True)
    followupChars: Mapped[int | None] = mapped_column(Integer, nullable=True)
    toolCount: Mapped[int | None] = mapped_column(Integer, nullable=True)
    placeboMemoryId: Mapped[int | None] = mapped_column(Integer, nullable=True)
    featureVersion: Mapped[int | None] = mapped_column(Integer, nullable=True)
    itemCount: Mapped[int] = mapped_column(Integer, default=0)
    labelledCount: Mapped[int] = mapped_column(Integer, default=0)
    eventUseful: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    eventRelevant: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    candidateIds: Mapped[list | None] = mapped_column(JSON, nullable=True)
    renderedIds: Mapped[list | None] = mapped_column(JSON, nullable=True)
    poolIds: Mapped[list | None] = mapped_column(JSON, nullable=True)
    featureIds: Mapped[list[int] | None] = mapped_column(JSON, nullable=True)
    features: Mapped[dict[str, list[float | int | None]] | None] = mapped_column(
        JSON, nullable=True
    )
    eventFeatures: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    contractVersion: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Effective extra-pool sampling design (head/tail targets, extra budget, fill ceiling, base
    # budget) in force when the item set was planned. NULL = a row written before the design was
    # recorded, i.e. the head 2 / tail 4 design.
    samplingDesign: Mapped[dict | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    memoryId: Mapped[int | None] = mapped_column(Integer, nullable=True)
    digestId: Mapped[int | None] = mapped_column(Integer, nullable=True)
    label: Mapped[str | None] = mapped_column(String(32), nullable=True)
    evidenceCutoffAt: Mapped[str | None] = mapped_column(String, nullable=True)
    evidenceOptInAt: Mapped[str | None] = mapped_column(String, nullable=True)
    evidenceAsOfAt: Mapped[str | None] = mapped_column(String, nullable=True)
    evidenceFingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    memoryChars: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # The extended judge's whole-block verdict. NULL = a row the extended judge did not write.
    blockEffect: Mapped[str | None] = mapped_column(String, nullable=True)


POOL_EXTRA_HEAD_STRATUM = "pool_extra_head"
POOL_EXTRA_TAIL_STRATUM = "pool_extra_tail"
POOL_EXTRA_STRATA = frozenset({POOL_EXTRA_HEAD_STRATUM, POOL_EXTRA_TAIL_STRATUM})

STUDY_JUDGE_KIND_PRIMARY = "study-paid"
STUDY_JUDGE_KIND_CROSS = "study-paid-cross"
STUDY_JUDGE_KIND_ORACLE = "study-oracle"
STUDY_JUDGE_KINDS = frozenset(
    {STUDY_JUDGE_KIND_PRIMARY, STUDY_JUDGE_KIND_CROSS, STUDY_JUDGE_KIND_ORACLE}
)
STUDY_STRATA = frozenset(
    {
        "study_census_r1",
        "study_anchor_r1",
        "study_census_r2",
        "study_pool_r1",
        "study_pool_r2",
        "study_pilot_primary",
        "study_pilot_a0",
        "study_cross_census",
        "study_cross_anchor",
        "study_oracle",
    }
)


class MemoryUsefulnessLabel(MemoryBase):
    """Per-memory labels without feature vectors or FKs.

    ``sampleStratum`` in ``POOL_EXTRA_STRATA`` marks the stratified extra pool sample: judged
    and stored for offline study, but absent from the default export and invisible to
    every live reader (aggregates and label metrics), which exclude those strata. The only way
    to export them is the master-admin ``strata=extended`` export. Only the historical
    reconstruction validator, the cross-model secondary, the purge/delete paths and owned_label
    (by id) touch them otherwise. ``sampleStratum`` in ``STUDY_STRATA`` marks an offline
    relevance-study label, imported under a ``STUDY_JUDGE_KINDS`` judgement and hidden from the
    same readers as the extra pool strata; the retention sweep spares those judgements.
    """

    __tablename__ = "memory_usefulness_label"
    __table_args__ = (
        UniqueConstraint(
            "judgementId", "memoryId", name="uq_memory_usefulness_label_judgementId_memoryId"
        ),
        Index("ix_memory_usefulness_label_userId_judgedAt", "userId", "judgedAt"),
        Index("ix_memory_usefulness_label_memoryId", "memoryId"),
        Index("ix_memory_usefulness_label_eventId", "eventId"),
        CheckConstraint(
            '"taskRelevance" IS NULL OR '
            "\"taskRelevance\" IN ('relevant', 'irrelevant', 'unknown')",
            name="ck_memory_usefulness_label_taskRelevance",
        ),
        CheckConstraint(
            "\"observedUse\" IS NULL OR \"observedUse\" IN ('used', 'not_observed', 'unknown')",
            name="ck_memory_usefulness_label_observedUse",
        ),
        CheckConstraint(
            '"coverageReason" IS NULL OR "coverageReason" IN ('
            "'none', 'missing_task_context', 'missing_assistant_evidence', 'tool_names_only', "
            "'empty_item', 'truncated_context', 'ambiguous_evidence', 'tool_results_only')",
            name="ck_memory_usefulness_label_coverageReason",
        ),
        CheckConstraint(
            "\"value\" IS NULL OR \"value\" IN ('critical', 'helpful', 'marginal', 'none')",
            name="ck_memory_usefulness_label_value",
        ),
        CheckConstraint(
            "\"alreadyKnown\" IS NULL OR \"alreadyKnown\" IN ('yes', 'no', 'unknown')",
            name="ck_memory_usefulness_label_alreadyKnown",
        ),
        CheckConstraint(
            '"usefulShare" IS NULL OR "usefulShare" IN '
            "('all', 'most', 'some', 'little', 'none')",
            name="ck_memory_usefulness_label_usefulShare",
        ),
        CheckConstraint(
            "\"possiblyOutdated\" IS NULL OR \"possiblyOutdated\" IN ('yes', 'no', 'unknown')",
            name="ck_memory_usefulness_label_possiblyOutdated",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    judgementId: Mapped[int] = mapped_column(Integer)
    eventId: Mapped[int] = mapped_column(Integer)
    memoryId: Mapped[int] = mapped_column(Integer)
    presentedPosition: Mapped[int] = mapped_column(Integer)
    userId: Mapped[str] = mapped_column(String)
    eventTs: Mapped[str] = mapped_column(String, default="", server_default="")
    judgedAt: Mapped[str] = mapped_column(String)
    itemKind: Mapped[str] = mapped_column(String)
    rendered: Mapped[bool] = mapped_column(Boolean)
    renderedRank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    candidateRank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    poolRank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    renderedChars: Mapped[int | None] = mapped_column(Integer, nullable=True)
    contentChars: Mapped[int | None] = mapped_column(Integer, nullable=True)
    itemInclusionProb: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidenceSource: Mapped[str | None] = mapped_column(String, nullable=True)
    evidenceVerified: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    sampleStratum: Mapped[str | None] = mapped_column(String, nullable=True)
    label: Mapped[str | None] = mapped_column(String, nullable=True)
    rationale: Mapped[str | None] = mapped_column(String, nullable=True)
    tier: Mapped[str | None] = mapped_column(String, nullable=True)
    role: Mapped[str | None] = mapped_column(String, nullable=True)
    knowledgeType: Mapped[str | None] = mapped_column(String, nullable=True)
    ageBucket: Mapped[str | None] = mapped_column(String, nullable=True)
    rowClass: Mapped[str | None] = mapped_column(String, nullable=True)
    projectRelation: Mapped[str | None] = mapped_column(String, nullable=True)
    goldLabel: Mapped[str | None] = mapped_column(String, nullable=True)
    goldSource: Mapped[str | None] = mapped_column(String, nullable=True)
    goldAt: Mapped[str | None] = mapped_column(String, nullable=True)
    goldBy: Mapped[str | None] = mapped_column(String, nullable=True)
    crossModelChecked: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="0", default=False
    )
    crossModelLabel: Mapped[str | None] = mapped_column(String, nullable=True)
    crossModelAgreement: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    crossModelJudgeVersion: Mapped[str | None] = mapped_column(String, nullable=True)
    taskRelevance: Mapped[str | None] = mapped_column(String, nullable=True)
    observedUse: Mapped[str | None] = mapped_column(String, nullable=True)
    coverageReason: Mapped[str | None] = mapped_column(String, nullable=True)
    # Judge-time membership of the unrendered pool's eligible set, written only on
    # ``random_pool`` / ``pool_extra_*`` labels so the two-phase estimate is reproducible from
    # the export. NULL = any other stratum, or a row written before it was recorded.
    poolEligible: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    # The extended judge's per-item fields. NULL = a row the extended judge did not write.
    # ``duplicateOfMemoryId`` has no CHECK and no foreign key, as no id column in this schema has.
    value: Mapped[str | None] = mapped_column(String, nullable=True)
    alreadyKnown: Mapped[str | None] = mapped_column(String, nullable=True)
    usefulShare: Mapped[str | None] = mapped_column(String, nullable=True)
    possiblyOutdated: Mapped[str | None] = mapped_column(String, nullable=True)
    hasDuplicate: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    duplicateOfMemoryId: Mapped[int | None] = mapped_column(Integer, nullable=True)


class UsefulnessSettlement(MemoryBase):
    """Durable, content-free judge settlement ledger.

    One row per (userId, eventId, evidenceVersion) judge case that was deferred or is
    awaiting a fenced claim. Carries only ids, closed-vocabulary enums, counters and ISO
    timestamps — never content, prompts, rationale, tokens or keys — and no foreign keys
    (schema-wide convention). ``claimNonce`` fences every transition after the claim; a
    ``started`` row is never auto-retried (it becomes ``uncertain`` instead).
    """

    __tablename__ = "usefulness_settlement"
    __table_args__ = (
        UniqueConstraint(
            "userId",
            "eventId",
            "evidenceVersion",
            name="uq_usefulness_settlement_userId_eventId_evidenceVersion",
        ),
        CheckConstraint(
            "\"snapshotSource\" IN ('consolidation', 'agent_idle')",
            name="ck_usefulness_settlement_snapshotSource",
        ),
        CheckConstraint(
            "state IN ('pending', 'claimed', 'started', 'settled', 'uncertain', 'abandoned')",
            name="ck_usefulness_settlement_state",
        ),
        CheckConstraint(
            '"deferralReason" IS NULL OR "deferralReason" = \'awaiting_bounded_closure\'',
            name="ck_usefulness_settlement_deferralReason",
        ),
        CheckConstraint("attempts >= 0", name="ck_usefulness_settlement_attempts"),
        Index("ix_usefulness_settlement_state_dueAt", "state", "dueAt"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    eventId: Mapped[int] = mapped_column(Integer, nullable=False)
    evidenceVersion: Mapped[int] = mapped_column(Integer, nullable=False)
    snapshotSource: Mapped[str] = mapped_column(String, nullable=False)
    state: Mapped[str] = mapped_column(String, nullable=False, default="pending")
    deferralReason: Mapped[str | None] = mapped_column(String, nullable=True)
    dueAt: Mapped[str] = mapped_column(String, nullable=False)
    claimNonce: Mapped[str | None] = mapped_column(String, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    createdAt: Mapped[str] = mapped_column(String, nullable=False)
    updatedAt: Mapped[str] = mapped_column(String, nullable=False)
    settledAt: Mapped[str | None] = mapped_column(String, nullable=True)


class UsefulnessToolExcerpt(MemoryBase):
    """Judge-evidence-only, scrubbed, capped tool_result excerpts.

    Owner-scoped text kept solely so the usefulness judge can see what a tool returned. Never
    read by recall or export paths; rows expire after a 7-day TTL and leave with the owner's
    erasure. No foreign keys (schema-wide convention).
    """

    __tablename__ = "usefulness_tool_excerpt"
    __table_args__ = (
        Index(
            "ix_usefulness_tool_excerpt_userId_sessionId_agentId_ts",
            "userId",
            "sessionId",
            "agentId",
            "ts",
        ),
        Index("ix_usefulness_tool_excerpt_createdAt", "createdAt"),
        Index("ix_usefulness_tool_excerpt_userId_project", "userId", "project"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    project: Mapped[str | None] = mapped_column(String, nullable=True)
    sessionId: Mapped[str | None] = mapped_column(String, nullable=True)
    agentId: Mapped[str | None] = mapped_column(String, nullable=True)
    parentAgentId: Mapped[str | None] = mapped_column(String, nullable=True)
    correlationId: Mapped[str | None] = mapped_column(String, nullable=True)
    ts: Mapped[str] = mapped_column(String, nullable=False)
    tool: Mapped[str] = mapped_column(String, nullable=False)
    isError: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    excerpt: Mapped[str] = mapped_column(Text, nullable=False)
    omittedChars: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    createdAt: Mapped[str] = mapped_column(String, nullable=False)


class MemoryDedupLabel(MemoryBase):
    """One row per (claim, candidate) pair of one adjudicated dedup claim.

    The core only owns the schema and the user purge. An add-on writes, retains and erases the
    rows through the ``dedup_labels`` hook and the erasure provider. ``claimText`` is the only
    column that holds user content and stays NULL unless the add-on stores it. Every other
    column is an id, a hash, a count or an enum. No foreign keys (schema-wide convention), so a
    row outlives the memories it names.
    """

    __tablename__ = "memory_dedup_label"
    __table_args__ = (
        UniqueConstraint(
            "userId",
            "sourcePath",
            "claimHash",
            "existingMemoryId",
            "judgeModel",
            "promptHash",
            "dryRun",
            name="uq_memory_dedup_label_pair",
        ),
        Index("ix_memory_dedup_label_userId_createdAt", "userId", "createdAt"),
        Index("ix_memory_dedup_label_userId_project", "userId", "project"),
        Index("ix_memory_dedup_label_userId_sessionId", "userId", "sessionId"),
        Index("ix_memory_dedup_label_existingMemoryId", "existingMemoryId"),
        Index("ix_memory_dedup_label_createdAt", "createdAt"),
        CheckConstraint(
            "\"sourcePath\" IN ('ingest-facts', 'ingest-procedures', 'retro-sweep')",
            name="ck_memory_dedup_label_sourcePath",
        ),
        CheckConstraint(
            "applied IN ('folded', 'superseded', 'stored', 'reported', 'wouldMerge')",
            name="ck_memory_dedup_label_applied",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    project: Mapped[str | None] = mapped_column(String, nullable=True)
    sessionId: Mapped[str | None] = mapped_column(String, nullable=True)
    runId: Mapped[str] = mapped_column(String, nullable=False)
    createdAt: Mapped[str] = mapped_column(String, nullable=False)
    sourcePath: Mapped[str] = mapped_column(String, nullable=False)
    dryRun: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    incomingMemoryId: Mapped[int | None] = mapped_column(Integer, nullable=True)
    claimHash: Mapped[str] = mapped_column(String, nullable=False)
    claimChars: Mapped[int] = mapped_column(Integer, nullable=False)
    claimTier: Mapped[str | None] = mapped_column(String, nullable=True)
    claimKnowledgeType: Mapped[str | None] = mapped_column(String, nullable=True)
    claimText: Mapped[str | None] = mapped_column(Text, nullable=True)
    existingMemoryId: Mapped[int] = mapped_column(Integer, nullable=False)
    existingTier: Mapped[str | None] = mapped_column(String, nullable=True)
    existingKnowledgeType: Mapped[str | None] = mapped_column(String, nullable=True)
    existingProject: Mapped[str | None] = mapped_column(String, nullable=True)
    existingChars: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cosine: Mapped[float | None] = mapped_column(Float, nullable=True)
    candidateRank: Mapped[int] = mapped_column(Integer, nullable=False)
    candidateCount: Mapped[int] = mapped_column(Integer, nullable=False)
    named: Mapped[bool] = mapped_column(Boolean, nullable=False)
    rawNamed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    rawDecision: Mapped[str | None] = mapped_column(String, nullable=True)
    decision: Mapped[str] = mapped_column(String, nullable=False)
    gate: Mapped[str | None] = mapped_column(String, nullable=True)
    outcome: Mapped[str] = mapped_column(String, nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    barUsed: Mapped[float | None] = mapped_column(Float, nullable=True)
    applied: Mapped[str] = mapped_column(String, nullable=False)
    judgeModel: Mapped[str] = mapped_column(String, nullable=False)
    promptHash: Mapped[str] = mapped_column(String, nullable=False)


class SubagentTurnFactRun(MemoryBase):
    """One counts-only ledger row for each run of the subagent turn-facts stage, per mode.

    The row is also the done marker of the stage. A run that has a row for its
    ``(reportId, mode)`` is never processed again for that mode. ``reportId`` is the id of the
    run's ``agent_reported`` row in ``session_memory``. ``arm`` is ``shadow``, ``on`` or
    ``holdout``. ``status`` is ``ok``, ``no_items`` or ``skipped``. A failed run writes no row.
    The row holds counts, a model name, a prompt hash and a cost, and never any text, project
    or session. No foreign keys (schema-wide convention), so a row outlives the memories it names.
    """

    __tablename__ = "subagent_turn_fact_run"
    __table_args__ = (
        UniqueConstraint("reportId", "mode", name="uq_subagent_turn_fact_run_reportId_mode"),
        Index("ix_subagent_turn_fact_run_userId_createdAt", "userId", "createdAt"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    reportId: Mapped[int] = mapped_column(Integer, nullable=False)
    mode: Mapped[str] = mapped_column(String, nullable=False)
    arm: Mapped[str] = mapped_column(String, nullable=False)
    model: Mapped[str | None] = mapped_column(String, nullable=True)
    promptHash: Mapped[str | None] = mapped_column(String, nullable=True)
    inputChars: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    windows: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    truncatedWindows: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    status: Mapped[str] = mapped_column(String, nullable=False)
    items: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    rejects: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    folded: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    newRows: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    wouldSupersede: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    costUsd: Mapped[float] = mapped_column(Float, nullable=False, server_default="0")
    createdAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO (now_iso())


class MemoryUsefulnessCrosscheck(MemoryBase):
    """Content-free paired model agreement, never causal utility or arbitration."""

    __tablename__ = "memory_usefulness_crosscheck"
    __table_args__ = (
        Index(
            "uq_memory_crosscheck_owner_primary_version",
            "userId",
            "primaryJudgementId",
            "crosscheckVersion",
            unique=True,
        ),
        Index("ix_memory_crosscheck_owner_time", "userId", "judgedAt"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    # No FK: purge and session erasure delete judgement rows, and a FK would make those fail.
    primaryJudgementId: Mapped[int] = mapped_column(Integer, nullable=False)
    eventId: Mapped[int] = mapped_column(Integer, nullable=False)
    memoryId: Mapped[int] = mapped_column(Integer, nullable=False)
    digestId: Mapped[int] = mapped_column(Integer, nullable=False)
    primaryVersion: Mapped[str] = mapped_column(String(80), nullable=False)
    crosscheckVersion: Mapped[str] = mapped_column(String(160), nullable=False)
    taxonomyVersion: Mapped[int] = mapped_column(Integer, nullable=False)
    primaryModel: Mapped[str] = mapped_column(String(200), nullable=False)
    secondaryModel: Mapped[str] = mapped_column(String(200), nullable=False)
    judgedAt: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    secondaryLabel: Mapped[str | None] = mapped_column(String(32), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    agreement: Mapped[bool | None] = mapped_column(Boolean, nullable=True)


class MemoryUsefulnessBackfillRun(MemoryBase):
    """One operator-bounded historical crosscheck run; content-free counters and hashes only."""

    __tablename__ = "memory_usefulness_backfill_run"
    __table_args__ = (
        Index("uq_memory_backfill_run_owner_idempotency", "userId", "idempotencyHash", unique=True),
        Index("ix_memory_backfill_run_userId", "userId"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)  # uuid4
    userId: Mapped[str] = mapped_column(String, nullable=False)
    idempotencyHash: Mapped[str] = mapped_column(String(64), nullable=False)
    requestHash: Mapped[str] = mapped_column(String(64), nullable=False)
    spendCapMicroUsd: Mapped[int] = mapped_column(BigInteger, nullable=False)
    itemCap: Mapped[int] = mapped_column(Integer, nullable=False)
    committedMicroUsd: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    attemptedCount: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    secondaryModel: Mapped[str] = mapped_column(String(200), nullable=False)
    secondaryVersion: Mapped[str] = mapped_column(String(80), nullable=False)
    deadlineAt: Mapped[str] = mapped_column(String, nullable=False)
    planningSkips: Mapped[str] = mapped_column(
        Text, nullable=False, default="{}", server_default="{}"
    )  # canonical JSON {reason: count}; counts only, no content
    createdAt: Mapped[str] = mapped_column(String, nullable=False)
    updatedAt: Mapped[str] = mapped_column(String, nullable=False)


class MemoryUsefulnessBackfillItem(MemoryBase):
    """One planned secondary grading of a stored primary judgement; never holds prompt, reply,
    rationale, quote, key or raw error text."""

    __tablename__ = "memory_usefulness_backfill_item"
    __table_args__ = (
        Index(
            "uq_memory_backfill_item_owner_primary_version",
            "userId",
            "primaryJudgementId",
            "secondaryVersion",
            unique=True,
        ),
        Index("ix_memory_backfill_item_runId", "runId"),
        Index("ix_memory_backfill_item_userId", "userId"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)  # uuid4
    runId: Mapped[str] = mapped_column(
        ForeignKey("memory_usefulness_backfill_run.id", ondelete="CASCADE"), nullable=False
    )
    userId: Mapped[str] = mapped_column(String, nullable=False)
    primaryJudgementId: Mapped[int] = mapped_column(Integer, nullable=False)
    eventId: Mapped[int] = mapped_column(Integer, nullable=False)
    memoryId: Mapped[int] = mapped_column(Integer, nullable=False)
    digestId: Mapped[int] = mapped_column(Integer, nullable=False)
    sessionId: Mapped[str] = mapped_column(String, nullable=False)
    judgeModel: Mapped[str] = mapped_column(String(200), nullable=False)
    evidenceFingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    evidenceCutoffAt: Mapped[str] = mapped_column(String, nullable=False)
    evidenceOptInAt: Mapped[str] = mapped_column(String, nullable=False)
    evidenceAsOfAt: Mapped[str] = mapped_column(String, nullable=False)
    secondaryVersion: Mapped[str] = mapped_column(String(80), nullable=False)
    secondaryOptInAt: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    skipReason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    label: Mapped[str | None] = mapped_column(String(32), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    reservationMicroUsd: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    createdAt: Mapped[str] = mapped_column(String, nullable=False)
    settledAt: Mapped[str | None] = mapped_column(String, nullable=True)


class SessionMemory(MemoryBase):
    """Enriched, embedded, concept-tagged memory row (hybrid retrieval index, tiered).

    MemTrunk memory feature. Captured turns
    carry a 1:1 `sessionContentId` link back to their source row; derived rows
    (episodic digests / semantic facts / procedural rows written by consolidation) and
    knowledge-doc rows have none (NULL). `content` is a redacted copy (denormalized so
    lexical/dense search and injection never need a hot join back to session_content).
    `embedding` is a unit-length float32 BLOB on SQLite via the `Vector` TypeDecorator (see
    vector_type.py; an older row may hold JSON text, which a read still accepts). On PostgreSQL
    it is a native fixed-width pgvector `vector(VECTOR_DIM)` column. An HNSW/cosine index over
    the half-precision expression `embedding::halfvec(VECTOR_DIM)` serves the parent dense leg.
    The column is paired with `embeddingModel` (which embedder produced the vector: the model-switch
    seam).

    Tier columns (all additive): `tier` places the row in the
    working/episodic/semantic/procedural/knowledge hierarchy; `sourceIds` is the
    consolidation lineage (ids of the rows this one was derived from); `consolidatedAt`
    stamps a SOURCE row once a consolidation stage has consumed it; `docPath`/`docHash`
    identify a knowledge row's source file for change detection; `sourceSession` records
    which session harvested a knowledge row.
    """

    __tablename__ = "session_memory"
    __table_args__ = (
        Index("ix_session_memory_userId_sessionId", "userId", "sessionId"),
        Index("ix_session_memory_userId_ts", "userId", "ts"),
        Index("uq_session_memory_sessionContentId", "sessionContentId", unique=True),
        Index("ix_session_memory_userId_tier", "userId", "tier"),
        Index("ix_session_memory_userId_project_docPath", "userId", "project", "docPath"),
        Index("ix_session_memory_userId_project", "userId", "project"),
        Index("ix_session_memory_embeddingModel", "embeddingModel"),
        # The fetch_embedding_stale predicate pair (embeddingModel,
        # embedNextAttemptAt) was previously unindexed.
        Index("ix_session_memory_embed_pending", "embeddingModel", "embedNextAttemptAt"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sessionContentId: Mapped[int | None] = mapped_column(Integer, nullable=True)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    sessionId: Mapped[str | None] = mapped_column(String, nullable=True)
    # The workspace/project the memory came
    # from (copied from session_content at enrichment; derived rows inherit
    # their sources' project; knowledge rows are NULL = workspace-global).
    # Recall filters on it when project isolation is on (memoryCrossProject).
    project: Mapped[str | None] = mapped_column(String, nullable=True)
    ts: Mapped[str] = mapped_column(String, nullable=False)  # ISO — denormalized from source row
    role: Mapped[str] = mapped_column(String, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)  # redacted copy (FTS/rerank/inject)
    # Native fixed-width vector(VECTOR_DIM) on PostgreSQL — a single default
    # model means no mixed-width coexistence, so the column is fixed-width and its HNSW index is
    # the half-precision expression index (replacing the earlier dimension-less column). embeddingModel
    # still records which embedder produced each vector; dense search recalls only
    # current-model rows, and a NULL/mismatched model marks the row for the re-embed sweep.
    embedding: Mapped[list[float] | None] = mapped_column(Vector(VECTOR_DIM), nullable=True)
    embeddingModel: Mapped[str | None] = mapped_column(String, nullable=True)
    importance: Mapped[float | None] = mapped_column(Float, nullable=True)
    concepts: Mapped[list | None] = mapped_column(JSON, nullable=True)  # convenience mirror
    enrichedAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO (store.now_iso())
    tier: Mapped[str] = mapped_column(String, nullable=False, server_default="working")
    sourceIds: Mapped[list | None] = mapped_column(JSON, nullable=True)  # lineage
    consolidatedAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO
    docPath: Mapped[str | None] = mapped_column(String, nullable=True)  # knowledge rows only
    docHash: Mapped[str | None] = mapped_column(String, nullable=True)  # sha256 (change detect)
    # Which session harvested this row — provenance for capture-from-context
    # knowledge rows; not a query/ownership filter, debugging only.
    sourceSession: Mapped[str | None] = mapped_column(String, nullable=True)
    # Typed project knowledge + confidence lifecycle (derived rows only —
    # verbatim turns never decay or supersede; additive discipline).
    knowledgeType: Mapped[str | None] = mapped_column(String, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    reinforcements: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    lastReinforcedAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO
    lastDecayedAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO (decay anchor)
    isLatest: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="1")
    # Access-reinforcement — injection-path recall hits bump
    # the counter; recently-accessed derived rows are exempt from decay, and
    # scoring can blend a retrieval-strength bonus (memory_access_weight,
    # default 0.0 = inert).
    accessCount: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    lastAccessedAt: Mapped[str | None] = mapped_column(String, nullable=True)
    # A permanently-unembeddable row (bad bytes, oversized content, a
    # crashing embedder) must be able to leave the re-embed selection set without
    # being lost — capped exponential backoff quarantines it instead of an
    # unbounded retry loop or a silent drop. embedNextAttemptAt NULL = immediately
    # eligible; embedLastError is the exception TYPE name only, never a message.
    embedAttempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    embedNextAttemptAt: Mapped[str | None] = mapped_column(String, nullable=True)
    embedLastError: Mapped[str | None] = mapped_column(String, nullable=True)
    # Explicit validity interval for a derived row, distinct from `ts`
    # (the immutable event-time coordinate). Read contract: COALESCE(tvalid, ts)
    # is the validity start -- tvalid IS NULL means "identical to ts", not
    # missing data; tvalidEnd IS NULL means "no known end" (still valid /
    # unknown duration). tvalid is populated ONLY when an explicit interval was
    # detected in the source content -- never as a redundant copy of ts. No
    # writer sets these yet: write-path interval detection was measured against
    # realistic interval phrasing (memory/retrieval/temporal.py's parse_time_window) and
    # fires on almost none of it, so it is reserved for a more capable
    # detector.
    tvalid: Mapped[str | None] = mapped_column(String, nullable=True)
    tvalidEnd: Mapped[str | None] = mapped_column(String, nullable=True)
    # Populated by the fact-tier supersession mechanism
    # (supersede_memory), NOT written here -- carried in this migration so
    # retiring a fact can record which successor replaced it without a second
    # migration on this hot table. Mirrors MemoryRelation.supersededBy.
    supersededBy: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # ISO wall clock of the last time the retro dedup sweep
    # (memory/ingestion/dedup_sweep.py) showed this row to the adjudicator. NULL =
    # never swept, which is the sweep's seed predicate -- so this column is its
    # resume cursor: a bounded invocation stamps what it judged and the next one
    # neither re-adjudicates nor re-spends on it.
    dedupCheckedAt: Mapped[str | None] = mapped_column(String, nullable=True)
    # Capture-time provenance copied verbatim from the source session_content row at
    # enrichment (like `project`); derived and knowledge rows carry NULL. Read as a
    # PRECONDITION on promotion into a durable tier by
    # memory/ingestion/consolidation._origin_promotable — NULL passes there (unknown
    # provenance is not hostile provenance), only a positively disqualifying value
    # withholds a turn — and, as the same fact at retention time, by
    # memory/repositories/session_memory._expiry_clause, which exempts a withheld turn from
    # digest-gated expiry since it will never have a digest. Closed sets:
    # MEMORY_ORIGIN_CLASSES / MEMORY_SESSION_KINDS / MEMORY_NON_PROMOTABLE_*.
    originClass: Mapped[str | None] = mapped_column(String, nullable=True)
    sessionKind: Mapped[str | None] = mapped_column(String, nullable=True)
    # The capture turn's agent id, copied verbatim at enrichment. NULL on a root turn and on
    # every row that existed before the column; nothing is backfilled, so NULL does not prove
    # a root turn for an old row.
    agentId: Mapped[str | None] = mapped_column(String, nullable=True)
    # ISO stamp set only on source working rows with sessionKind='subagent' once the
    # agent-report consumer has processed (or deliberately skipped) them
    # -- that consumer's resume cursor, never touched by consolidation. NULL on
    # every existing row, which is the "not yet reported" the pending predicate selects.
    # The PG-only partial index over that predicate lives in the migration, not here.
    agentReportAt: Mapped[str | None] = mapped_column(String, nullable=True)


class SessionMemoryArchive(MemoryBase):
    """One memory the retention sweep removed from ``session_memory``, kept as an inactive copy.

    The sweep archives and deletes in one transaction, so a row is here exactly when its live row
    went. The archive never feeds recall, injection or consolidation. It keeps the verbatim text
    only for an owner whose session-content consent held at archive time. For any other owner
    ``contentZ``, ``codec`` and ``rawBytes`` are all NULL, and the row holds ids and metadata
    only. ``memoryId`` is the id the live row had. It is not the key, because a SQLite id can be
    reused after a delete. No foreign keys (schema-wide convention), so the archive outlives the
    capture turn named by ``sessionContentId``. The enrichment anti-join reads that column, so a
    surviving turn is not enriched into a second live row.
    """

    __tablename__ = "session_memory_archive"
    __table_args__ = (
        Index("ix_session_memory_archive_userId_ts", "userId", "ts"),
        Index("ix_session_memory_archive_userId_project", "userId", "project"),
        Index("ix_session_memory_archive_archivedAt", "archivedAt"),
        Index("ix_session_memory_archive_sessionContentId", "sessionContentId"),
        CheckConstraint(
            '("contentZ" IS NULL) = (codec IS NULL) AND ("contentZ" IS NULL) = ("rawBytes" IS NULL)',
            name="ck_session_memory_archive_content_all_or_none",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    memoryId: Mapped[int] = mapped_column(Integer, nullable=False)
    sessionContentId: Mapped[int | None] = mapped_column(Integer, nullable=True)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    sessionId: Mapped[str | None] = mapped_column(String, nullable=True)
    project: Mapped[str | None] = mapped_column(String, nullable=True)
    ts: Mapped[str] = mapped_column(String, nullable=False)
    role: Mapped[str] = mapped_column(String, nullable=False)
    tier: Mapped[str] = mapped_column(String, nullable=False)
    contentZ: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    codec: Mapped[str | None] = mapped_column(String(16), nullable=True)
    rawBytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    importance: Mapped[float | None] = mapped_column(Float, nullable=True)
    originClass: Mapped[str | None] = mapped_column(String, nullable=True)
    sessionKind: Mapped[str | None] = mapped_column(String, nullable=True)
    accessCount: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    lastAccessedAt: Mapped[str | None] = mapped_column(String, nullable=True)
    archivedAt: Mapped[str] = mapped_column(String, nullable=False)


class MemoryCaptureTurn(MemoryBase):
    """Memory's inbox of captured conversation turns: the only raw turn text memory reads.

    The gateway (and memory's own direct ingest) pushes redacted turns here through
    ``memory.api.capture_turns``; enrichment, agent reports, usefulness evidence and the
    injection signal worker read them back. ``id`` is the join target of
    ``session_memory.sessionContentId``: the backfill pinned ``id`` to the gateway row id it
    copied, so every pre-existing link still resolves. ``sqlite_autoincrement`` stops a deleted
    top id being reused, because a reused id would read as "already enriched" through the unique
    ``sessionContentId`` index and the new turn would never be enriched.

    ``captureKey`` is the dedup identity, unique per user and never written into a gateway row:
    ``rt:`` live gateway rows, ``imp:<turn id>`` every turn that arrives with its own identity
    (an imported transcript turn or a direct-ingest turn: the gateway table already shared one
    turn-id namespace between them, so the backfill maps both to ``imp:`` and a re-import or
    re-ingest of a pre-migration turn dedups), ``sc:`` backfilled live rows. ``retentionExempt`` is the explicit retention policy (imported and
    ingested turns are kept past the capture window); it is a flag, not inferred from provenance.
    """

    __tablename__ = "memory_capture_turn"
    __table_args__ = (
        Index("uq_memory_capture_turn_userId_captureKey", "userId", "captureKey", unique=True),
        Index("ix_memory_capture_turn_userId_sessionId", "userId", "sessionId"),
        Index("ix_memory_capture_turn_sessionId", "sessionId"),
        Index("ix_memory_capture_turn_ts", "ts"),
        Index("ix_memory_capture_turn_correlationId", "correlationId"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    captureKey: Mapped[str] = mapped_column(String, nullable=False)
    ts: Mapped[str] = mapped_column(String, nullable=False)  # ISO timestamp
    userId: Mapped[str] = mapped_column(String, nullable=False)
    project: Mapped[str | None] = mapped_column(String, nullable=True)  # full workspace path
    sessionId: Mapped[str | None] = mapped_column(String, nullable=True)
    agentId: Mapped[str | None] = mapped_column(String, nullable=True)
    role: Mapped[str] = mapped_column(String, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)  # redacted before it is pushed
    toolUses: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON, redacted
    sessionKind: Mapped[str | None] = mapped_column(String, nullable=True)
    originClass: Mapped[str | None] = mapped_column(String, nullable=True)
    correlationId: Mapped[str | None] = mapped_column(String, nullable=True)
    retentionExempt: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")


class MemoryConcept(MemoryBase):
    """Deterministic keyphrase/concept extracted from a SessionMemory row.

    MemTrunk memory feature. Link table
    powering concept-graph expansion in recall(); no FK constraints (schema-wide
    convention — see SessionContent, RequestLog, etc).
    """

    __tablename__ = "memory_concept"
    __table_args__ = (
        Index("ix_memory_concept_memoryId", "memoryId"),
        Index("ix_memory_concept_userId_concept", "userId", "concept"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    memoryId: Mapped[int] = mapped_column(Integer, nullable=False)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    concept: Mapped[str] = mapped_column(String, nullable=False)


class SessionMemoryChunk(MemoryBase):
    """Sub-turn embedding chunk for long SessionMemory rows (per-turn embedding
    chunking). memory/ingestion/enrichment.py's reembed_batch, gated by
    chunking_enabled(), is the write path. Recall reads these rows.

    MemTrunk memory feature. A SessionMemory
    row whose content exceeds the embedder's practical chunk size is split into
    ordered (memoryId, chunkIndex) rows here, each independently embedded — mirroring
    SessionMemory's dialect-aware `embedding` column (native pgvector
    `vector(VECTOR_DIM)` + HNSW/cosine index on PostgreSQL, float32 BLOB on SQLite).
    No FK to session_memory (schema-wide convention — see MemoryConcept,
    MemoryEntityMention). `userId` is denormalized so the dense chunk query can
    filter ownership directly, without a join back to session_memory.
    """

    __tablename__ = "session_memory_chunk"
    __table_args__ = (
        Index(
            "uq_session_memory_chunk_memoryId_chunkIndex",
            "memoryId",
            "chunkIndex",
            unique=True,
        ),
        Index("ix_session_memory_chunk_memoryId", "memoryId"),
        Index("ix_session_memory_chunk_userId", "userId"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    memoryId: Mapped[int] = mapped_column(Integer, nullable=False)
    chunkIndex: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(VECTOR_DIM), nullable=True)
    embeddingModel: Mapped[str | None] = mapped_column(String, nullable=True)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    project: Mapped[str | None] = mapped_column(String, nullable=True)


class MemoryEntity(MemoryBase):
    """Typed, deduped entity node in the memory knowledge graph.

    MemTrunk memory feature (modelled on
    agentmemory's graph nodes, held in indexed SQL). Identity is
    (userId, entityType, normalizedName); `name` keeps the presentable surface
    form. Created untyped ('concept') by the deterministic enrichment extractor;
    the LLM consolidation pass upgrades types and adds relations. No FK
    constraints (schema-wide convention).
    """

    __tablename__ = "memory_entity"
    __table_args__ = (
        Index(
            "uq_memory_entity_owner_type_name",
            "userId",
            "entityType",
            "normalizedName",
            unique=True,
        ),
        Index("ix_memory_entity_userId_normalizedName", "userId", "normalizedName"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    normalizedName: Mapped[str] = mapped_column(String, nullable=False)
    entityType: Mapped[str] = mapped_column(String, nullable=False, server_default="concept")
    mentionCount: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    firstSeenTs: Mapped[str] = mapped_column(String, nullable=False)  # ISO
    lastSeenTs: Mapped[str] = mapped_column(String, nullable=False)  # ISO


class MemoryEntityMention(MemoryBase):
    """Entity -> memory provenance link — the join that turns a graph
    hit into recall candidates (agentmemory's sourceObservationIds equivalent).
    """

    __tablename__ = "memory_entity_mention"
    __table_args__ = (
        Index("ix_memory_entity_mention_memoryId", "memoryId"),
        Index("uq_memory_entity_mention_pair", "entityId", "memoryId", unique=True),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entityId: Mapped[int] = mapped_column(Integer, nullable=False)
    memoryId: Mapped[int] = mapped_column(Integer, nullable=False)
    userId: Mapped[str] = mapped_column(String, nullable=False)


class MemoryRelation(MemoryBase):
    """Typed, weighted, BI-TEMPORAL edge between two memory entities.

    Weight semantics (agentmemory's grading, kept): 1.0 = explicit statement,
    0.5 = inferred, 0.1 = speculative. Bi-temporal versioning: a new conflicting
    (source, target, type) edge stamps the old one `isLatest=false` +
    `tvalidEnd` + `supersededBy` instead of overwriting — the as-of/knowledge-
    update machinery agentmemory built but never wired. `sourceMemoryIds` is the
    extraction provenance (JSON list of session_memory ids).
    """

    __tablename__ = "memory_relation"
    __table_args__ = (
        Index("ix_memory_relation_userId_source", "userId", "sourceEntityId"),
        Index("ix_memory_relation_userId_target", "userId", "targetEntityId"),
        Index("ix_memory_relation_latest", "sourceEntityId", "targetEntityId", "isLatest"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    sourceEntityId: Mapped[int] = mapped_column(Integer, nullable=False)
    targetEntityId: Mapped[int] = mapped_column(Integer, nullable=False)
    relationType: Mapped[str] = mapped_column(String, nullable=False)
    weight: Mapped[float] = mapped_column(Float, nullable=False, server_default="0.5")
    sourceMemoryIds: Mapped[list | None] = mapped_column(JSON, nullable=True)
    tvalid: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO validity start
    tvalidEnd: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO validity end
    isLatest: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="1")
    supersededBy: Mapped[int | None] = mapped_column(Integer, nullable=True)
    createdAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO


class UserSummarizerConfig(MemoryBase):
    """Per-user, per-task memory-summarizer LLM config (self-service, with an
    ordered candidate chain and runtime failover).

    Composite PK (userId, task, ordinal) — one row per CANDIDATE in a task's
    (digest, facts, procedures, adjudicator) ordered failover chain, no FK (schema-wide
    convention: cross-table references are plain String ids). `ordinal` orders
    the chain; ordinal 0 is the primary candidate (the sole pre-chain config,
    backfilled to 0 by the migration). The endpoint key is stored sealed in
    `apiKeyCiphertext` (MEMORY_ENDPOINT_ENCRYPTION_KEY); `apiKey` is the LEGACY
    plaintext column, read only until the startup step seals it and writes nothing new. Neither
    may appear in an API-facing serialization — see memory/repositories/summarizer_config.py
    for the masked vs raw read paths.
    `keySource`/`keyId` are provenance labels: "raw" is a pasted endpoint key; "inbound-key" and
    "provider-key" mark rows the gateway materialised from a proxy key / provider key it holds,
    which memory resolves exactly like a raw row (the instance gateway for "inbound-key").
    """

    __tablename__ = "user_summarizer_config"
    __table_args__ = (
        Index("ix_user_summarizer_config_userId_task_id", "userId", "task", "id", unique=True),
    )

    id: Mapped[str] = mapped_column(String, nullable=False)
    userId: Mapped[str] = mapped_column(String, primary_key=True)
    task: Mapped[str] = mapped_column(String, primary_key=True)
    ordinal: Mapped[int] = mapped_column(Integer, primary_key=True, server_default="0")
    provider: Mapped[str] = mapped_column(String, nullable=False, server_default="anthropic")
    baseUrl: Mapped[str | None] = mapped_column(String, nullable=True)
    apiKey: Mapped[str | None] = mapped_column(
        String, nullable=True
    )  # LEGACY plaintext secret; sealed into apiKeyCiphertext at startup, never masked-read
    apiKeyCiphertext: Mapped[str | None] = mapped_column(String, nullable=True)
    model: Mapped[str | None] = mapped_column(String, nullable=True)
    maxTokens: Mapped[int] = mapped_column(Integer, nullable=False, server_default="2048")
    keySource: Mapped[str] = mapped_column(String, nullable=False, server_default="raw")
    keyId: Mapped[str | None] = mapped_column(String, nullable=True)
    createdAt: Mapped[str] = mapped_column(String)  # ISO timestamp string
    updatedAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO timestamp string
    extra: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)  # forward-compat


class MemoryPrincipal(MemoryBase):
    """Memory's mirror of one gateway user: the raw consent and scope inputs memory reads.

    Written only by the gateway (``memory.api.upsert_principal``), inside the same transaction
    as the user write it mirrors, and never read back by the gateway. Raw inputs rather than a
    precomputed "memory effective" verdict: agent-report consent reads a different subset than
    the recall gate, so each derives its own predicate over these columns. Every flag has a
    CLOSED storage default and the row is simply absent for an unknown user, so a half-written
    or missing row can only deny, never grant. ``links`` is the user's whole pathKey -> gitKey
    map, always read whole and never joined. ``version`` increments per content change so a
    later out-of-process push can be applied idempotently and in order.
    """

    __tablename__ = "memory_principal"

    userId: Mapped[str] = mapped_column(String, primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    approvedAt: Mapped[str | None] = mapped_column(String, nullable=True)
    role: Mapped[str] = mapped_column(String, nullable=False, server_default="member")
    orgId: Mapped[str | None] = mapped_column(String, nullable=True)
    memoryEnabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    memorySelfEnabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    memoryAdminEnabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    sessionContentOptIn: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    captureUnattributedEnabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="0"
    )
    agentMemoryOptInAt: Mapped[str | None] = mapped_column(String, nullable=True)
    usefulnessJudgeOptInAt: Mapped[str | None] = mapped_column(String, nullable=True)
    usefulnessJudgeEnabledAt: Mapped[str | None] = mapped_column(String, nullable=True)
    usefulnessCrosscheckOptInAt: Mapped[str | None] = mapped_column(String, nullable=True)
    usefulnessJudgeEnabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="0"
    )
    summarizerFallbackAllowed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="0"
    )
    links: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    memoryGrants: Mapped[dict] = mapped_column(JSON, nullable=False, server_default=text("'{}'"))
    memorySelf: Mapped[dict] = mapped_column(JSON, nullable=False, server_default=text("'{}'"))
    version: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default="1")
    syncedAt: Mapped[str] = mapped_column(String, nullable=False)


class MemoryPrincipalOrg(MemoryBase):
    """Memory's mirror of one gateway organization: the two inputs that gate its members.

    A member whose ``orgId`` has no row here is CLOSED (memory_open), so an org deleted at the
    gateway fails closed even though the gateway itself treats a dangling org as unrestricted.
    """

    __tablename__ = "memory_principal_org"

    orgId: Mapped[str] = mapped_column(String, primary_key=True)
    memoryEnabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    memoryDefaults: Mapped[dict] = mapped_column(JSON, nullable=False, server_default=text("'{}'"))
    version: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default="1")
    syncedAt: Mapped[str] = mapped_column(String, nullable=False)


class MemoryPrincipalProject(MemoryBase):
    """Memory's mirror of one ``user_project_memory`` row: a user's per-project dimension state.

    Same column names and semantics as the gateway's table so the SQL predicates that join it
    (enrichment eligibility, agent-report consent) retarget mechanically. A table rather than a
    JSON column on the principal because two readers are SQL anti-joins. Absence of a row means
    every dimension sits at its default, exactly as at the gateway; ``telemetryCaptureEnabled``
    is deliberately not mirrored (a gateway-only dimension memory never reads).
    """

    __tablename__ = "memory_principal_project"

    userId: Mapped[str] = mapped_column(String, primary_key=True)
    project: Mapped[str] = mapped_column(String, primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    injectDisabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    captureEnabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="1")
    deepMemoryEnabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    deepMemoryDisabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    judgeAdminValue: Mapped[str | None] = mapped_column(Text, nullable=True)
    judgeEnabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=false())
    judgeDisabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=false())
    judgeGrantedAt: Mapped[str | None] = mapped_column(String, nullable=True)


class MemoryProjectShare(MemoryBase):
    """Cross-user memory-sharing pool membership (memory project-sharing).

    MemTrunk-only feature. One row per (project, userId)
    opt-in: the user has joined that project's memory-sharing pool, so their own
    captured memory for it becomes visible to every other pool member, and theirs
    to them — a single symmetric toggle, not separate give/receive flags. Distinct
    from UserProjectMemory (a user's own per-project inject/capture/Deep-memory
    toggles) and Team (budget/governance only, no memory wiring); this table
    carries no other state. The recall-side scope-widening resolver reads this table.
    A row alone grants nothing: recall pools only members of one organization.
    A row whose project key has the reserved prefix of
    ``repositories.memory_project_share`` is a leave mark and no membership.
    No FKs (schema-wide convention).
    """

    __tablename__ = "memory_project_share"
    __table_args__ = (
        Index("ix_memory_project_share_project_userId", "project", "userId", unique=True),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)  # uuid4
    project: Mapped[str] = mapped_column(String, nullable=False)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    joinedAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO timestamp string
    extra: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)  # forward-compat


class ProjectMemorySource(MemoryBase):
    """Per-user project-to-project memory-source relationship (project memory sources).

    Generalized table: one row per (userId, project, sourceProject) declaring that
    *project* (the reading/declaring project) may pull in *sourceProject*'s own memory
    as extra recall context. Two independent creation paths write ``kind``:
    ``kind="submodule-auto"`` rows are detected from a ``.gitmodules`` declaration
    observed in a proxied request body (extracted by the host) and used by the host's
    session-project resolver to EXCLUDE a known submodule's
    own remote from ever winning the declaring project's own git-identity resolution —
    the fix for a submodule's ``git remote -v`` "origin" line poisoning the parent
    project's cached identity; ``kind="manual"`` rows are written only by an explicit
    user action in the host's console, independent
    of any git relationship. The creation default is kind-dependent: the
    ``kind="submodule-auto"`` CREATE path opts its row in (``recallEnabled=True``) so a
    superproject reads its submodule's memory without duplicating shared submodule
    knowledge into every parent, while a ``kind="manual"`` row keeps the column default
    (False) — declaring an arbitrary cross-project relationship and opting the caller's
    OWN recall into it stay two distinct acts. Only creation differs; no re-detection
    ever rewrites an existing row's ``recallEnabled``. The recall-side widening
    (``memory.injection.recall_injection._expand_linked_source_scope``, reading
    ``memory.repositories.project_memory_sources.source_recall_state_by_project``) preserves
    explicit OFF states and is one-directional: a row is looked up only by its DECLARING
    project, never by its source, so a row never implies or creates its reverse. Both
    the capture-time exclusion above and the reconciliation-ambiguity filter
    consult ONLY ``kind="submodule-auto"`` rows — a manual, domain-knowledge-based link
    carries no git evidence and has no bearing on either. Self-scoped only — never
    read/written across users. No FKs (schema-wide convention).
    """

    __tablename__ = "project_memory_source"
    __table_args__ = (
        Index(
            "ix_project_memory_source_userId_project_sourceProject",
            "userId",
            "project",
            "sourceProject",
            unique=True,
        ),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)  # uuid4
    userId: Mapped[str] = mapped_column(String, nullable=False)
    project: Mapped[str] = mapped_column(String, nullable=False)
    sourceProject: Mapped[str] = mapped_column(String, nullable=False)
    kind: Mapped[str] = mapped_column(String, nullable=False)  # "submodule-auto" | "manual"
    # relative checkout path from the .gitmodules block; null for a kind="manual" row
    submodulePath: Mapped[str | None] = mapped_column(String, nullable=True)
    branch: Mapped[str | None] = mapped_column(String, nullable=True)  # declared branch, if any
    recallEnabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    createdAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO timestamp string
    updatedAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO timestamp string


class ConsolidationJob(MemoryBase):
    """One durable, claimable working->episodic consolidation unit of work.

    MemTrunk memory reliability feature. The
    consolidation worker enqueues one row per idle session (upsert on (userId, sessionId)),
    then claims a batch atomically so that — across blue-green colours / multiple
    instances — a session is digested by AT MOST one worker at a time (Postgres:
    ``FOR UPDATE SKIP LOCKED``; the SQLite test engine relies on single-writer
    serialization + the status re-check in the claim UPDATE). ``status`` walks
    pending -> claimed -> done|failed|dead; a ``failed`` job retries after
    ``nextAttemptAt`` (exponential backoff) until ``attempts`` reaches the dead-letter
    threshold, then parks as ``dead`` for admin requeue. Holds only operational
    routing state — never prompt/credential content; ``lastError`` stores the caught
    exception's TYPE name only (safe by construction, mirrors WorkerHeartbeat). Additive
    and expand-safe for blue-green (the old colour simply never reads it).
    """

    __tablename__ = "consolidation_job"
    __table_args__ = (
        Index("uq_consolidation_job_userId_sessionId", "userId", "sessionId", unique=True),
        Index("ix_consolidation_job_status_nextAttemptAt", "status", "nextAttemptAt"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    sessionId: Mapped[str] = mapped_column(String, nullable=False)
    project: Mapped[str | None] = mapped_column(String, nullable=True)  # filled at process time
    status: Mapped[str] = mapped_column(
        String, nullable=False, default="pending", server_default="pending"
    )  # pending | claimed | done | failed | dead
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    nextAttemptAt: Mapped[str | None] = mapped_column(
        String, nullable=True
    )  # ISO — retry not-before
    lastError: Mapped[str | None] = mapped_column(Text, nullable=True)  # exception TYPE name only
    claimedAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO
    claimedBy: Mapped[str | None] = mapped_column(
        String, nullable=True
    )  # instance tag (observability)
    createdAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO (store.now_iso())
    updatedAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO (store.now_iso())

    # Fault/deliberate/neutral deferral classification. lastDeferReason
    # is drawn from consolidation_jobs.DeferReason (a pure function maps it to its
    # deliberate|fault|neutral kind — no separate kind column). deferrals counts
    # CONSECUTIVE same-reason deferrals: reset to 1 on a reason change, reset to 0 by
    # complete()/fail(). A "cancelled" release leaves all four fields untouched.
    lastDeferReason: Mapped[str | None] = mapped_column(String, nullable=True)
    lastDeferAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO
    lastDeferError: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )  # exception TYPE name only
    deferrals: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")

    # The later chances of a dead job (ingestion/dead_revive.py). attempts stays at a revive.
    reviveCount: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    deadAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO, last death
    reviveNotBefore: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO, next chance


class ConsolidationJobProgress(MemoryBase):
    """Cross-process liveness channel for ONE in-flight consolidation claim.

    At most one row per currently-``claimed``
    ConsolidationJob — ``jobId`` mirrors ``consolidation_job.id`` (no FK, matching this
    schema's convention). The worker owning the claim refreshes ``heartbeatAt``/``units``
    as it completes units of work, and the reaper reads that freshness to tell a
    worker that DIED mid-digest apart from one still legitimately chewing a huge session
    — a distinction ``claimedAt`` alone cannot make, since it is stamped once at claim
    time and never refreshed, which is what forced the old lease to be a worst-case guess.

    Deliberately a SEPARATE table, never a column on ``consolidation_job``: the
    digest write transaction UPDATEs the job row (``complete()``) and holds that row lock
    until its single commit, so a heartbeat written from its own short session would queue
    on that tuple lock — and in the dangerous direction, a heartbeat holding the row makes
    ``complete()`` block under the memory-pool ``statement_timeout`` and roll back
    the ENTIRE digest. A table the write transaction never touches cannot contend at all,
    so the worker may heartbeat freely through the whole write phase.

    ISO strings, never real TIMESTAMPs — house rule: every other time column in this
    schema is an ISO string from ``store.now_iso()``. No index on ``heartbeatAt``: the
    table holds at most ``consolidationMaxConcurrency`` live rows, so the reaper's
    correlated lookup is a PK probe and any scan is a handful of rows. Holds only
    operational liveness, never prompt/credential content (``phase`` is a fixed
    code-chosen label, ``claimedBy`` an instance tag).
    """

    __tablename__ = "consolidation_job_progress"

    jobId: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    claimedBy: Mapped[str | None] = mapped_column(
        String, nullable=True
    )  # instance tag owning the claim
    heartbeatAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO (store.now_iso())
    phase: Mapped[str | None] = mapped_column(String, nullable=True)  # coarse label: digest | write
    units: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    updatedAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO (store.now_iso())


class EmbedWorkerState(MemoryBase):
    """Adaptive embed-batch AIMD state + throughput window for one embed worker,
    upserted every enrichment tick.

    Cross-process observability channel (web/jobs split): the jobs-role
    enrichment tick is the only writer; the web-role API reads this row for the
    Memory settings page's embedder throughput block — the same proven pattern as
    EmbedderHealth/WorkerHeartbeat rather than a new mechanism. batchSize/batchCeiling
    persist the AIMD state across a jobs restart: without persistence, every
    restart would reset to the ceiling and immediately re-OOM the embedder sidecar.
    lastFailureType is an exception TYPE name only, never a raw message (no credential
    surface, mirrors ConsolidationJob.lastError / WorkerHeartbeat.lastError). Holds no
    prompt/credential content. workerName is the ON CONFLICT DO UPDATE target.
    """

    __tablename__ = "embed_worker_state"

    workerName: Mapped[str] = mapped_column(String, primary_key=True)
    batchSize: Mapped[int | None] = mapped_column(Integer, nullable=True)
    batchCeiling: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rowsEmbedded: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    windowRows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    windowStartedAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO
    ratePerMin: Mapped[float | None] = mapped_column(Float, nullable=True)
    lastFailureKind: Mapped[str | None] = mapped_column(String, nullable=True)
    lastFailureType: Mapped[str | None] = mapped_column(
        String, nullable=True
    )  # exception TYPE name only
    lastFailureAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO
    consecutiveUnavailable: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    cleanStreak: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    lastOkAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO
    updatedAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO


class DigestSpendDaily(MemoryBase):
    """Per-(userId, UTC-day) accumulator of ESTIMATED LLM-digest spend.

    The durable, cross-instance spend counter behind the
    consolidation worker's per-user daily digest budget (dailyDigestSpendCapUsd). The
    worker pre-flight reads today's accumulated cost before resolving/invoking any
    summarizer and skips a user over cap (a lookup error is treated as over-cap —
    err toward NOT spending); it upsert-increments the estimated cost of its paid
    calls here, also for a digest that stored nothing. Rows hold only a running $ estimate + a digest count — never
    prompt/credential content. Composite PK (userId, bucketDay) is the ON CONFLICT
    DO UPDATE target. Additive and expand-safe for blue-green.
    """

    __tablename__ = "digest_spend_daily"

    userId: Mapped[str] = mapped_column(String, primary_key=True)
    bucketDay: Mapped[str] = mapped_column(String, primary_key=True)  # "YYYY-MM-DD" (UTC)
    costUsd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0, server_default="0")
    digestCount: Mapped[int] = mapped_column(
        BigInteger, nullable=False, default=0, server_default="0"
    )
    updatedAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO (store.now_iso())


class MemoryAttemptFence(MemoryBase):
    """Durable claim/lease/attempt counter and spend reservation of one billable attempt.

    One row per (userId, family, subjectKey); the unique index is the idempotency key the
    claim upserts against, so at most one live claim exists and ``attempts`` is never reset
    by a restart. ``subjectKey`` is a sha256 of the family tuple (an agentId is
    client-asserted, so it is hashed, never stored). ``nonce`` rotates on every claim and is
    the CAS token a settle must present; ``bucketDay`` pins the digest_spend_daily day the
    reservation went into so a settle after midnight corrects that day, not today's.
    Holds no content: ``lastError`` is an exception TYPE name only, ``sessionId``/``project``
    are purge-scoping hints. Retained by a user purge like digest_spend_daily; erasure
    semantics for these hints are not decided yet. Additive and expand-safe for blue-green.
    """

    __tablename__ = "memory_attempt_fence"
    __table_args__ = (
        Index(
            "uq_memory_attempt_fence_user_family_subject",
            "userId",
            "family",
            "subjectKey",
            unique=True,
        ),
        Index("ix_memory_attempt_fence_status_leaseUntil", "status", "leaseUntil"),
        Index("ix_memory_attempt_fence_userId_sessionId", "userId", "sessionId"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    family: Mapped[str] = mapped_column(String, nullable=False)
    subjectKey: Mapped[str] = mapped_column(String, nullable=False)
    sessionId: Mapped[str | None] = mapped_column(String, nullable=True)
    project: Mapped[str | None] = mapped_column(String, nullable=True)
    status: Mapped[str] = mapped_column(String, nullable=False)  # started|settled|failed|unknown
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    maxAttempts: Mapped[int] = mapped_column(Integer, nullable=False)
    nonce: Mapped[str] = mapped_column(String(32), nullable=False)
    leaseUntil: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO
    bucketDay: Mapped[str] = mapped_column(String, nullable=False)  # "YYYY-MM-DD" (UTC)
    reservationUsd: Mapped[float] = mapped_column(Float, nullable=False)
    chargedUsd: Mapped[float | None] = mapped_column(Float, nullable=True)
    costKnown: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    spentUsd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0, server_default="0")
    lastError: Mapped[str | None] = mapped_column(String, nullable=True)  # exception TYPE name only
    createdAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO (store.now_iso())
    updatedAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO (store.now_iso())
    settledAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO


def _probe_fts5() -> bool:
    """Best-effort detection of FTS5 support in the active sqlite3 build.

    Some stock/minimal SQLite builds omit FTS5; this probes with a real (in-memory,
    throwaway) ``CREATE VIRTUAL TABLE`` rather than parsing ``PRAGMA compile_options``
    so the result is exact rather than string-matched against a compile-flag name.
    """
    import sqlite3  # noqa: PLC0415

    try:
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE VIRTUAL TABLE _fts5_probe USING fts5(x)")
        finally:
            conn.close()
        return True
    except sqlite3.OperationalError:
        return False


FTS5_AVAILABLE: bool = _probe_fts5()


@event.listens_for(SessionMemory.__table__, "after_create")
def _create_session_memory_fts(target: Any, connection: Connection, **kw: Any) -> None:
    """Create the SQLite FTS5 external-content index + sync triggers (sqlite only).

    No-ops on every other dialect — PostgreSQL gets its `tsvector`/GIN index via the
    Alembic migration instead — and no-ops when FTS5_AVAILABLE is False (defensive
    fallback for a stock interpreter without FTS5; repo lexical search degrades to a
    LIKE scan in that case).
    """
    if connection.dialect.name != "sqlite" or not FTS5_AVAILABLE:
        return
    connection.execute(
        text(
            "CREATE VIRTUAL TABLE IF NOT EXISTS session_memory_fts USING fts5("
            "content, content='session_memory', content_rowid='id')"
        )
    )
    connection.execute(
        text(
            "CREATE TRIGGER IF NOT EXISTS session_memory_ai AFTER INSERT ON session_memory BEGIN "
            "INSERT INTO session_memory_fts(rowid, content) VALUES (new.id, new.content); END"
        )
    )
    connection.execute(
        text(
            "CREATE TRIGGER IF NOT EXISTS session_memory_ad AFTER DELETE ON session_memory BEGIN "
            "INSERT INTO session_memory_fts(session_memory_fts, rowid, content) "
            "VALUES('delete', old.id, old.content); END"
        )
    )
    connection.execute(
        text(
            "CREATE TRIGGER IF NOT EXISTS session_memory_au AFTER UPDATE ON session_memory BEGIN "
            "INSERT INTO session_memory_fts(session_memory_fts, rowid, content) "
            "VALUES('delete', old.id, old.content); "
            "INSERT INTO session_memory_fts(rowid, content) VALUES (new.id, new.content); END"
        )
    )


class EmbedderHealth(MemoryBase):
    """Latest /healthz probe result for one embedder URL (embedder health probe
    status).

    Keyed by ``url`` (not append-only like
    the host's metrics samples) — the health sampler upserts
    one row per currently-configured endpoint every tick, so this table always
    reflects the latest probe per URL, not a time series. Was originally
    single-row (a single-embedder invariant enforced by the repo's
    ``delete_other_urls``); the N-endpoint priority failover lifted that
    invariant with NO schema change, exactly as anticipated here — the table
    was already list/pool-friendly, keyed by url rather than a singleton id.
    ``prune_urls_not_in`` now keeps the table in sync with the configured set
    (a row for a removed/renamed endpoint is deleted, not merely superseded).
    ``lastAlertedStatus``/``lastAlertBucket`` hold the alert dedupe state that
    ``claim_unhealthy_alert`` and ``claim_recovery`` write.
    """

    __tablename__ = "embedder_health"

    url: Mapped[str] = mapped_column(String, primary_key=True)
    status: Mapped[str] = mapped_column(String)  # "ok" | "unhealthy" | "disabled"
    latencyMs: Mapped[float | None] = mapped_column(Float, nullable=True)
    model: Mapped[str | None] = mapped_column(String, nullable=True)
    dim: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reranker: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    # The loaded reranker model name from /healthz — the gateway
    # displays it from the probe (it no longer carries the reranker-model config).
    rerankerModel: Mapped[str | None] = mapped_column(String, nullable=True)
    version: Mapped[str | None] = mapped_column(String, nullable=True)
    checkedAt: Mapped[str] = mapped_column(String)  # ISO timestamp (store.now_iso())
    lastError: Mapped[str | None] = mapped_column(String, nullable=True)
    consecutiveFailures: Mapped[int] = mapped_column(Integer, default=0)

    # --- alert dedupe state (written by claim_unhealthy_alert / claim_recovery) ---
    lastAlertedStatus: Mapped[str | None] = mapped_column(String, nullable=True)
    lastAlertBucket: Mapped[str | None] = mapped_column(String, nullable=True)

    # The health sampler increments this + stamps lastRecoveryAt on an
    # unhealthy -> ok transition. From the gateway's vantage point that transition
    # IS the sidecar-restart signal (embedder OOM-kill loop visibility).
    recoveries: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    lastRecoveryAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO


class MemorySetting(MemoryBase):
    """Admin-tunable memory knobs, one row per camelCase key (value JSON, nullable)."""

    __tablename__ = "memory_setting"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    value: Mapped[dict | None] = mapped_column(JSON)


class MemoryGatewayPolicy(MemoryBase):
    """The one row of gateway-owned policy memory reads but never decides.

    Written only by the gateway (``memory.api.upsert_gateway_policy``), as a full replace, and
    never read back by it. ``sessionCaptureEnabled`` is the global gate on paid agent reports and
    ``priceOverrides`` the admin's manual rates ({provider: {model: rates}}), which win over the
    vendored catalog field by field. No row, or an unreadable one, means the closed defaults: capture
    off, catalog prices only. No ``userId``, so a user purge never touches it.
    """

    __tablename__ = "memory_gateway_policy"
    __table_args__ = (CheckConstraint("id = 1", name="ck_memory_gateway_policy_single_row"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    sessionCaptureEnabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    priceOverrides: Mapped[dict] = mapped_column(JSON, nullable=False, server_default="{}")
    syncedAt: Mapped[str] = mapped_column(String, nullable=False)


class MemoryFallbackSummarizer(MemoryBase):
    """The one instance-wide fallback summarizer endpoint, set by a master admin at runtime.

    A user's chain ends in it only while the mirrored principal carries ``summarizerFallbackAllowed``
    and the user's day spend is under ``dailyCapUsd`` (0 = never serves). The endpoint is concrete:
    ``keySource`` ("raw" or "provider-key") and ``keyId`` are provenance labels, and a
    "provider-key" row stops serving once ``ownerUserId`` is no longer an enabled master admin. The
    key lives only sealed in ``apiKeyCiphertext`` (MEMORY_ENDPOINT_ENCRYPTION_KEY) and never appears in
    an API-facing serialization. Memory's own table: it has no gateway counterpart and no ``userId``,
    so a user purge never touches it.
    """

    __tablename__ = "memory_fallback_summarizer"
    __table_args__ = (CheckConstraint("id = 1", name="ck_memory_fallback_summarizer_single_row"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    provider: Mapped[str] = mapped_column(String, nullable=False)
    baseUrl: Mapped[str | None] = mapped_column(String, nullable=True)
    model: Mapped[str] = mapped_column(String, nullable=False)
    keySource: Mapped[str] = mapped_column(String, nullable=False, server_default="raw")
    keyId: Mapped[str | None] = mapped_column(String, nullable=True)
    ownerUserId: Mapped[str | None] = mapped_column(String, nullable=True)
    apiKeyCiphertext: Mapped[str | None] = mapped_column(String, nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    dailyCapUsd: Mapped[float] = mapped_column(Float, nullable=False, server_default="1.0")
    updatedAt: Mapped[str] = mapped_column(String, nullable=False)
    updatedBy: Mapped[str | None] = mapped_column(String, nullable=True)


class MemoryEvent(MemoryBase):
    """Memory's outbox of operator and user alerts: written by memory, drained by the gateway.

    Memory never reaches the gateway's notification tables; it records what it wants said here and
    the gateway reads the unacked rows (``memory.api.list_unacked_memory_events``), turns each
    into its own deduped notification, then acks the ids. A crash between those two steps
    redelivers the event, which the gateway absorbs through the notification's own unread
    ``dedupeKey`` check. ``kind`` is the notification type the gateway delivers. ``audience`` is
    ``admins`` (fan-out to every admin) or ``user`` (only ``subjectUserId``). ``subjectUserId``
    also names the user an admin-audience event is about, so a user purge erases it. The table
    stays bounded with no consumer attached: every emit prunes rows past a fixed age and count.
    """

    __tablename__ = "memory_event"
    __table_args__ = (
        CheckConstraint("audience IN ('admins', 'user')", name="ck_memory_event_audience"),
        Index("ix_memory_event_subjectUserId", "subjectUserId"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    createdAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO timestamp string
    kind: Mapped[str] = mapped_column(String, nullable=False)
    severity: Mapped[str] = mapped_column(String, nullable=False)
    audience: Mapped[str] = mapped_column(String, nullable=False)
    subjectUserId: Mapped[str | None] = mapped_column(String, nullable=True)
    dedupeKey: Mapped[str] = mapped_column(String, nullable=False)
    title: Mapped[str] = mapped_column(String, nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    link: Mapped[str | None] = mapped_column(String, nullable=True)
    metadataJson: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    ackedAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO timestamp string


class MemoryDataMigration(MemoryBase):
    """One verified copy of memory's rows out of a gateway database (``db migrate-memory-data``).

    Keyed by the fingerprint of the source (host, port, database and its Alembic head), so a
    second source is a second row. ``tables`` holds the per-table row count and content checksum
    the copy was verified against; ``--finalize`` re-checks them before it erases the source.
    The table is memory's own and is never copied: it only exists in the memory database.
    """

    __tablename__ = "memory_data_migration"

    sourceFingerprint: Mapped[str] = mapped_column(String, primary_key=True)
    sourceHead: Mapped[str] = mapped_column(String, nullable=False)
    verifiedAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO timestamp string
    commandVersion: Mapped[str] = mapped_column(String, nullable=False)
    tables: Mapped[dict] = mapped_column(JSON, nullable=False)


class MemoryServiceApiKey(MemoryBase):
    """A key a standalone caller of the memory service presents on ``/mcp`` and ``/v1/ingest``.

    Service-owned: it names an opaque ``userId`` and never touches a gateway table, so the service
    authenticates its own callers with the gateway absent. The raw ``mk_`` key is shown once, at
    creation; only its sha256 (``keyHash``) and a short ``keyPrefix`` for recognising it in a
    listing are stored. ``scopes`` is the list of surfaces the key may reach (``mcp``, ``ingest``).
    A revoked key keeps its row, so a listing still shows what was minted and when it stopped.
    """

    __tablename__ = "memory_service_api_key"
    __table_args__ = (
        UniqueConstraint("keyHash", name="uq_memory_service_api_key_keyHash"),
        Index("ix_memory_service_api_key_userId", "userId"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    keyPrefix: Mapped[str] = mapped_column(String, nullable=False)
    keyHash: Mapped[str] = mapped_column(String, nullable=False)
    userId: Mapped[str] = mapped_column(String, nullable=False)
    scopes: Mapped[list] = mapped_column(JSON, nullable=False)
    createdAt: Mapped[str] = mapped_column(String, nullable=False)  # ISO timestamp string
    revokedAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO timestamp string
    lastUsedAt: Mapped[str | None] = mapped_column(String, nullable=True)  # ISO timestamp string
