"""Memory's baseline: its whole schema, created once in final form on an empty database.

Memory's tables used to live in the gateway's database, built by the gateway's Alembic history.
This revision is the single starting point of memory's own history: every table, index and
constraint, in the shape that history left them, plus the 34th table ``memory_data_migration``
that records a verified copy out of a gateway database. It is written as explicit DDL and never
derived from the ORM models, so a later model edit cannot change what this revision builds.

PostgreSQL only. The pgvector extension, the ``vector(384)`` embedding columns with their HNSW
cosine indexes, the generated ``content_tsv`` column with its GIN index and the partial indexes
are raw DDL, as in the gateway history this replaces. SQLite (tests, local use) never runs memory's
history: ``run_memory_migrations_upgrade_head`` builds it with ``MemoryBase.metadata.create_all``.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0001_memory_baseline"
down_revision = None
branch_labels = None
depends_on = None

# memory_capture_turn ids start above every id the gateway-side table ever issued, so rows copied
# in by ``db migrate-memory-data`` and rows written since the cutover can never collide.
_CAPTURE_TURN_SEQUENCE_FLOOR = 1_000_000_000

_PARTIAL_INDEXES = (
    """CREATE INDEX ix_session_memory_agent_report_pending ON session_memory
    ("userId", project, "sessionId", ts)
    WHERE tier = 'working' AND "sessionKind" = 'subagent'
    AND "consolidatedAt" IS NOT NULL AND "agentReportAt" IS NULL""",
    """CREATE INDEX ix_session_memory_chunk_backfill_candidates ON session_memory
    ("embeddingModel", id) WHERE embedding IS NOT NULL""",
    """CREATE INDEX ix_session_memory_embed_backlog_attempts ON session_memory ("embedAttempts")
    WHERE length(content) > 0 AND "embedAttempts" > 0""",
    """CREATE INDEX ix_session_memory_embed_backlog_next_attempt ON session_memory
    ("embedNextAttemptAt") WHERE length(content) > 0 AND "embedNextAttemptAt" IS NOT NULL""",
    """CREATE INDEX ix_session_memory_embed_backlog_null_embedding ON session_memory (id)
    WHERE length(content) > 0 AND embedding IS NULL""",
    """CREATE INDEX ix_session_memory_working_unconsolidated ON session_memory
    ("userId", "sessionId", ts)
    WHERE tier = 'working' AND "consolidatedAt" IS NULL AND "sessionId" IS NOT NULL""",
)


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "consolidation_job",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("sessionId", sa.String(), nullable=False),
        sa.Column("project", sa.String(), nullable=True),
        sa.Column("status", sa.String(), server_default="pending", nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("nextAttemptAt", sa.String(), nullable=True),
        sa.Column("lastError", sa.Text(), nullable=True),
        sa.Column("claimedAt", sa.String(), nullable=True),
        sa.Column("claimedBy", sa.String(), nullable=True),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.Column("updatedAt", sa.String(), nullable=False),
        sa.Column("lastDeferReason", sa.String(), nullable=True),
        sa.Column("lastDeferAt", sa.String(), nullable=True),
        sa.Column("lastDeferError", sa.Text(), nullable=True),
        sa.Column("deferrals", sa.Integer(), server_default="0", nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_consolidation_job_status_nextAttemptAt",
        "consolidation_job",
        ["status", "nextAttemptAt"],
        unique=False,
    )
    op.create_index(
        "uq_consolidation_job_userId_sessionId",
        "consolidation_job",
        ["userId", "sessionId"],
        unique=True,
    )
    op.create_table(
        "consolidation_job_progress",
        sa.Column("jobId", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("claimedBy", sa.String(), nullable=True),
        sa.Column("heartbeatAt", sa.String(), nullable=True),
        sa.Column("phase", sa.String(), nullable=True),
        sa.Column("units", sa.Integer(), server_default="0", nullable=False),
        sa.Column("updatedAt", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("jobId"),
    )
    op.create_table(
        "digest_spend_daily",
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("bucketDay", sa.String(), nullable=False),
        sa.Column("costUsd", sa.Float(), server_default="0", nullable=False),
        sa.Column("digestCount", sa.BigInteger(), server_default="0", nullable=False),
        sa.Column("updatedAt", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("userId", "bucketDay"),
    )
    op.create_table(
        "embed_worker_state",
        sa.Column("workerName", sa.String(), nullable=False),
        sa.Column("batchSize", sa.Integer(), nullable=True),
        sa.Column("batchCeiling", sa.Integer(), nullable=True),
        sa.Column("rowsEmbedded", sa.BigInteger(), nullable=True),
        sa.Column("windowRows", sa.Integer(), nullable=True),
        sa.Column("windowStartedAt", sa.String(), nullable=True),
        sa.Column("ratePerMin", sa.Float(), nullable=True),
        sa.Column("lastFailureKind", sa.String(), nullable=True),
        sa.Column("lastFailureType", sa.String(), nullable=True),
        sa.Column("lastFailureAt", sa.String(), nullable=True),
        sa.Column("consecutiveUnavailable", sa.Integer(), server_default="0", nullable=False),
        sa.Column("cleanStreak", sa.Integer(), server_default="0", nullable=False),
        sa.Column("lastOkAt", sa.String(), nullable=True),
        sa.Column("updatedAt", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("workerName"),
    )
    op.create_table(
        "embedder_health",
        sa.Column("url", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("latencyMs", sa.Float(), nullable=True),
        sa.Column("model", sa.String(), nullable=True),
        sa.Column("dim", sa.Integer(), nullable=True),
        sa.Column("reranker", sa.Boolean(), nullable=True),
        sa.Column("rerankerModel", sa.String(), nullable=True),
        sa.Column("version", sa.String(), nullable=True),
        sa.Column("checkedAt", sa.String(), nullable=False),
        sa.Column("lastError", sa.String(), nullable=True),
        sa.Column("consecutiveFailures", sa.Integer(), nullable=False),
        sa.Column("lastAlertedStatus", sa.String(), nullable=True),
        sa.Column("lastAlertBucket", sa.String(), nullable=True),
        sa.Column("recoveries", sa.Integer(), server_default="0", nullable=False),
        sa.Column("lastRecoveryAt", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("url"),
    )
    op.create_table(
        "memory_agent_report",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("memoryId", sa.Integer(), nullable=False),
        sa.Column("sessionId", sa.String(), nullable=False),
        sa.Column("project", sa.String(), nullable=False),
        sa.Column("agentId", sa.String(), nullable=False),
        sa.Column("agentType", sa.String(length=80), nullable=True),
        sa.Column("selectionVersion", sa.String(length=80), nullable=False),
        sa.Column("promptVersion", sa.String(length=80), nullable=False),
        sa.Column("resolvedProvider", sa.String(length=80), nullable=False),
        sa.Column("resolvedModel", sa.String(length=160), nullable=False),
        sa.Column("candidateId", sa.String(), nullable=False),
        sa.Column("consentAt", sa.String(), nullable=False),
        sa.Column("attemptFenceId", sa.Integer(), nullable=False),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_memory_agent_report_owner_project",
        "memory_agent_report",
        ["userId", "project"],
        unique=False,
    )
    op.create_index(
        "ix_memory_agent_report_owner_session",
        "memory_agent_report",
        ["userId", "sessionId"],
        unique=False,
    )
    op.create_index(
        "uq_memory_agent_report_owner_attempt",
        "memory_agent_report",
        ["userId", "attemptFenceId"],
        unique=True,
    )
    op.create_index(
        "uq_memory_agent_report_owner_memory",
        "memory_agent_report",
        ["userId", "memoryId"],
        unique=True,
    )
    op.create_table(
        "memory_attempt_fence",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("family", sa.String(), nullable=False),
        sa.Column("subjectKey", sa.String(), nullable=False),
        sa.Column("sessionId", sa.String(), nullable=True),
        sa.Column("project", sa.String(), nullable=True),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("maxAttempts", sa.Integer(), nullable=False),
        sa.Column("nonce", sa.String(length=32), nullable=False),
        sa.Column("leaseUntil", sa.String(), nullable=True),
        sa.Column("bucketDay", sa.String(), nullable=False),
        sa.Column("reservationUsd", sa.Float(), nullable=False),
        sa.Column("chargedUsd", sa.Float(), nullable=True),
        sa.Column("costKnown", sa.Boolean(), nullable=True),
        sa.Column("spentUsd", sa.Float(), server_default="0", nullable=False),
        sa.Column("lastError", sa.String(), nullable=True),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.Column("updatedAt", sa.String(), nullable=False),
        sa.Column("settledAt", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_memory_attempt_fence_status_leaseUntil",
        "memory_attempt_fence",
        ["status", "leaseUntil"],
        unique=False,
    )
    op.create_index(
        "ix_memory_attempt_fence_userId_sessionId",
        "memory_attempt_fence",
        ["userId", "sessionId"],
        unique=False,
    )
    op.create_index(
        "uq_memory_attempt_fence_user_family_subject",
        "memory_attempt_fence",
        ["userId", "family", "subjectKey"],
        unique=True,
    )
    op.create_table(
        "memory_capture_turn",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("captureKey", sa.String(), nullable=False),
        sa.Column("ts", sa.String(), nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("project", sa.String(), nullable=True),
        sa.Column("sessionId", sa.String(), nullable=True),
        sa.Column("agentId", sa.String(), nullable=True),
        sa.Column("role", sa.String(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("toolUses", sa.Text(), nullable=True),
        sa.Column("sessionKind", sa.String(), nullable=True),
        sa.Column("originClass", sa.String(), nullable=True),
        sa.Column("correlationId", sa.String(), nullable=True),
        sa.Column("retentionExempt", sa.Boolean(), server_default="0", nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_memory_capture_turn_correlationId",
        "memory_capture_turn",
        ["correlationId"],
        unique=False,
    )
    op.create_index(
        "ix_memory_capture_turn_sessionId", "memory_capture_turn", ["sessionId"], unique=False
    )
    op.create_index("ix_memory_capture_turn_ts", "memory_capture_turn", ["ts"], unique=False)
    op.create_index(
        "ix_memory_capture_turn_userId_sessionId",
        "memory_capture_turn",
        ["userId", "sessionId"],
        unique=False,
    )
    op.create_index(
        "uq_memory_capture_turn_userId_captureKey",
        "memory_capture_turn",
        ["userId", "captureKey"],
        unique=True,
    )
    op.create_table(
        "memory_concept",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("memoryId", sa.Integer(), nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("concept", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_memory_concept_memoryId", "memory_concept", ["memoryId"], unique=False)
    op.create_index(
        "ix_memory_concept_userId_concept", "memory_concept", ["userId", "concept"], unique=False
    )
    op.create_table(
        "memory_data_migration",
        sa.Column("sourceFingerprint", sa.String(), nullable=False),
        sa.Column("sourceHead", sa.String(), nullable=False),
        sa.Column("verifiedAt", sa.String(), nullable=False),
        sa.Column("commandVersion", sa.String(), nullable=False),
        sa.Column("tables", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("sourceFingerprint"),
    )
    op.create_table(
        "memory_entity",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("normalizedName", sa.String(), nullable=False),
        sa.Column("entityType", sa.String(), server_default="concept", nullable=False),
        sa.Column("mentionCount", sa.Integer(), server_default="0", nullable=False),
        sa.Column("firstSeenTs", sa.String(), nullable=False),
        sa.Column("lastSeenTs", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_memory_entity_userId_normalizedName",
        "memory_entity",
        ["userId", "normalizedName"],
        unique=False,
    )
    op.create_index(
        "uq_memory_entity_owner_type_name",
        "memory_entity",
        ["userId", "entityType", "normalizedName"],
        unique=True,
    )
    op.create_table(
        "memory_entity_mention",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("entityId", sa.Integer(), nullable=False),
        sa.Column("memoryId", sa.Integer(), nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_memory_entity_mention_entityId", "memory_entity_mention", ["entityId"], unique=False
    )
    op.create_index(
        "ix_memory_entity_mention_memoryId", "memory_entity_mention", ["memoryId"], unique=False
    )
    op.create_index(
        "uq_memory_entity_mention_pair",
        "memory_entity_mention",
        ["entityId", "memoryId"],
        unique=True,
    )
    op.create_table(
        "memory_event",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("severity", sa.String(), nullable=False),
        sa.Column("audience", sa.String(), nullable=False),
        sa.Column("subjectUserId", sa.String(), nullable=True),
        sa.Column("dedupeKey", sa.String(), nullable=False),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("link", sa.String(), nullable=True),
        sa.Column("metadataJson", sa.JSON(), nullable=False),
        sa.Column("ackedAt", sa.String(), nullable=True),
        sa.CheckConstraint("audience IN ('admins', 'user')", name="ck_memory_event_audience"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_memory_event_subjectUserId", "memory_event", ["subjectUserId"], unique=False
    )
    op.create_table(
        "memory_gateway_policy",
        sa.Column("id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("sessionCaptureEnabled", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("priceOverrides", sa.JSON(), server_default="{}", nullable=False),
        sa.Column("syncedAt", sa.String(), nullable=False),
        sa.CheckConstraint("id = 1", name="ck_memory_gateway_policy_single_row"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "memory_injection_event",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("ts", sa.String(), nullable=False),
        sa.Column("correlationId", sa.String(), nullable=True),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("sessionId", sa.String(), nullable=True),
        sa.Column("agentId", sa.String(), nullable=True),
        sa.Column("parentAgentId", sa.String(), nullable=True),
        sa.Column("project", sa.String(), nullable=True),
        sa.Column("outcome", sa.String(), nullable=False),
        sa.Column("topRelevance", sa.Float(), nullable=True),
        sa.Column("rowCount", sa.Integer(), nullable=False),
        sa.Column("injectedChars", sa.Integer(), nullable=False),
        sa.Column("candidateIds", sa.JSON(), nullable=False),
        sa.Column("candidateScores", sa.JSON(), nullable=False),
        sa.Column("candidateDenseScores", sa.JSON(), nullable=False),
        sa.Column("renderedIds", sa.JSON(), nullable=False),
        sa.Column("poolIds", sa.JSON(), nullable=False),
        sa.Column("configFingerprint", sa.String(), nullable=True),
        sa.Column("signalsAt", sa.String(), nullable=True),
        sa.Column("renderedChars", sa.JSON(none_as_null=True), nullable=True),
        sa.Column("scorerVersion", sa.Integer(), nullable=True),
        sa.Column("replySource", sa.String(), nullable=True),
        sa.Column("candidateFeatures", sa.JSON(), nullable=True),
        sa.Column("selectorExperiment", sa.JSON(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_memory_injection_event_correlationId",
        "memory_injection_event",
        ["correlationId"],
        unique=False,
    )
    op.create_index(
        "ix_memory_injection_event_sessionId", "memory_injection_event", ["sessionId"], unique=False
    )
    op.create_index("ix_memory_injection_event_ts", "memory_injection_event", ["ts"], unique=False)
    op.create_index(
        "ix_memory_injection_event_userId_ts",
        "memory_injection_event",
        ["userId", "ts"],
        unique=False,
    )
    op.create_table(
        "memory_injection_signal",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("eventId", sa.Integer(), nullable=False),
        sa.Column("memoryId", sa.Integer(), nullable=False),
        sa.Column("attributed", sa.Boolean(), nullable=False),
        sa.Column("method", sa.String(), nullable=False),
        sa.Column("placeboMethod", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_memory_injection_signal_eventId", "memory_injection_signal", ["eventId"], unique=False
    )
    op.create_table(
        "memory_label_stat",
        sa.Column("scopeKind", sa.String(), nullable=False),
        sa.Column("scopeKey", sa.String(), nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("label", sa.String(), nullable=False),
        sa.Column("count", sa.BigInteger(), nullable=False),
        sa.Column("lastSeenAt", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("scopeKind", "scopeKey", "userId", "label"),
    )
    op.create_index(
        "ix_memory_label_stat_userId_scopeKind",
        "memory_label_stat",
        ["userId", "scopeKind"],
        unique=False,
    )
    op.create_table(
        "memory_principal",
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("approvedAt", sa.String(), nullable=True),
        sa.Column("role", sa.String(), server_default="member", nullable=False),
        sa.Column("orgId", sa.String(), nullable=True),
        sa.Column("memoryEnabled", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("memorySelfEnabled", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("memoryAdminEnabled", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("sessionContentOptIn", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("captureUnattributedEnabled", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("agentMemoryOptInAt", sa.String(), nullable=True),
        sa.Column("usefulnessJudgeOptInAt", sa.String(), nullable=True),
        sa.Column("usefulnessJudgeEnabledAt", sa.String(), nullable=True),
        sa.Column("usefulnessCrosscheckOptInAt", sa.String(), nullable=True),
        sa.Column("usefulnessJudgeEnabled", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("links", sa.JSON(), nullable=False),
        sa.Column("version", sa.BigInteger(), server_default="1", nullable=False),
        sa.Column("syncedAt", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("userId"),
    )
    op.create_table(
        "memory_principal_org",
        sa.Column("orgId", sa.String(), nullable=False),
        sa.Column("memoryEnabled", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("active", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("version", sa.BigInteger(), server_default="1", nullable=False),
        sa.Column("syncedAt", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("orgId"),
    )
    op.create_table(
        "memory_principal_project",
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("project", sa.String(), nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("injectDisabled", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("captureEnabled", sa.Boolean(), server_default="1", nullable=False),
        sa.Column("deepMemoryEnabled", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("deepMemoryDisabled", sa.Boolean(), server_default="0", nullable=False),
        sa.PrimaryKeyConstraint("userId", "project"),
    )
    op.create_table(
        "memory_project_share",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("project", sa.String(), nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("joinedAt", sa.String(), nullable=False),
        sa.Column("extra", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_memory_project_share_project_userId",
        "memory_project_share",
        ["project", "userId"],
        unique=True,
    )
    op.create_table(
        "memory_recall_stat",
        sa.Column("bucket", sa.String(), nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("project", sa.String(), nullable=False),
        sa.Column("metric", sa.String(), nullable=False),
        sa.Column("key", sa.String(), nullable=False),
        sa.Column("count", sa.BigInteger(), nullable=False),
        sa.PrimaryKeyConstraint("bucket", "userId", "project", "metric", "key"),
    )
    op.create_index(
        "ix_memory_recall_stat_userId_bucket",
        "memory_recall_stat",
        ["userId", "bucket"],
        unique=False,
    )
    op.create_table(
        "memory_relation",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("sourceEntityId", sa.Integer(), nullable=False),
        sa.Column("targetEntityId", sa.Integer(), nullable=False),
        sa.Column("relationType", sa.String(), nullable=False),
        sa.Column("weight", sa.Float(), server_default="0.5", nullable=False),
        sa.Column("sourceMemoryIds", sa.JSON(), nullable=True),
        sa.Column("tvalid", sa.String(), nullable=True),
        sa.Column("tvalidEnd", sa.String(), nullable=True),
        sa.Column("isLatest", sa.Boolean(), server_default="1", nullable=False),
        sa.Column("supersededBy", sa.Integer(), nullable=True),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_memory_relation_latest",
        "memory_relation",
        ["sourceEntityId", "targetEntityId", "isLatest"],
        unique=False,
    )
    op.create_index(
        "ix_memory_relation_userId_source",
        "memory_relation",
        ["userId", "sourceEntityId"],
        unique=False,
    )
    op.create_index(
        "ix_memory_relation_userId_target",
        "memory_relation",
        ["userId", "targetEntityId"],
        unique=False,
    )
    op.create_table(
        "memory_setting",
        sa.Column("key", sa.String(), nullable=False),
        sa.Column("value", sa.JSON(), nullable=True),
        sa.PrimaryKeyConstraint("key"),
    )
    op.create_table(
        "memory_usefulness_backfill_run",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("idempotencyHash", sa.String(length=64), nullable=False),
        sa.Column("requestHash", sa.String(length=64), nullable=False),
        sa.Column("spendCapMicroUsd", sa.BigInteger(), nullable=False),
        sa.Column("itemCap", sa.Integer(), nullable=False),
        sa.Column("committedMicroUsd", sa.BigInteger(), nullable=False),
        sa.Column("attemptedCount", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("secondaryModel", sa.String(length=200), nullable=False),
        sa.Column("secondaryVersion", sa.String(length=80), nullable=False),
        sa.Column("deadlineAt", sa.String(), nullable=False),
        sa.Column("planningSkips", sa.Text(), server_default="{}", nullable=False),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.Column("updatedAt", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_memory_backfill_run_userId", "memory_usefulness_backfill_run", ["userId"], unique=False
    )
    op.create_index(
        "uq_memory_backfill_run_owner_idempotency",
        "memory_usefulness_backfill_run",
        ["userId", "idempotencyHash"],
        unique=True,
    )
    op.create_table(
        "memory_usefulness_crosscheck",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("primaryJudgementId", sa.Integer(), nullable=False),
        sa.Column("eventId", sa.Integer(), nullable=False),
        sa.Column("memoryId", sa.Integer(), nullable=False),
        sa.Column("digestId", sa.Integer(), nullable=False),
        sa.Column("primaryVersion", sa.String(length=80), nullable=False),
        sa.Column("crosscheckVersion", sa.String(length=160), nullable=False),
        sa.Column("taxonomyVersion", sa.Integer(), nullable=False),
        sa.Column("primaryModel", sa.String(length=200), nullable=False),
        sa.Column("secondaryModel", sa.String(length=200), nullable=False),
        sa.Column("judgedAt", sa.String(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("secondaryLabel", sa.String(length=32), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("agreement", sa.Boolean(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_memory_crosscheck_owner_time",
        "memory_usefulness_crosscheck",
        ["userId", "judgedAt"],
        unique=False,
    )
    op.create_index(
        "uq_memory_crosscheck_owner_primary_version",
        "memory_usefulness_crosscheck",
        ["userId", "primaryJudgementId", "crosscheckVersion"],
        unique=True,
    )
    op.create_table(
        "memory_usefulness_judgement",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("eventId", sa.Integer(), nullable=False),
        sa.Column("eventTs", sa.String(), server_default="", nullable=False),
        sa.Column("judgedAt", sa.String(), nullable=False),
        sa.Column("hook", sa.String(), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("eventOutcome", sa.String(), nullable=True),
        sa.Column("scorerVersion", sa.Integer(), nullable=True),
        sa.Column("taxonomyVersion", sa.Integer(), nullable=False),
        sa.Column("judgeKind", sa.String(), nullable=True),
        sa.Column("judgeVersion", sa.String(length=80), nullable=False),
        sa.Column("sessionId", sa.String(), nullable=True),
        sa.Column("agentId", sa.String(), nullable=True),
        sa.Column("project", sa.String(), nullable=True),
        sa.Column("judgePromptVersion", sa.String(), nullable=True),
        sa.Column("judgeModel", sa.String(length=200), nullable=True),
        sa.Column("judgeOutputMode", sa.String(), nullable=True),
        sa.Column("windowClosedBy", sa.String(), nullable=True),
        sa.Column("placeboKind", sa.String(), nullable=True),
        sa.Column("configFingerprint", sa.String(), nullable=True),
        sa.Column("sampleRate", sa.Float(), server_default="1.0", nullable=False),
        sa.Column("inclusionProb", sa.Float(), nullable=True),
        sa.Column("costUsd", sa.Float(), nullable=True),
        sa.Column("topRelevance", sa.Float(), nullable=True),
        sa.Column("sessionOrdinal", sa.Integer(), nullable=True),
        sa.Column("requestChars", sa.Integer(), nullable=False),
        sa.Column("replyChars", sa.Integer(), nullable=False),
        sa.Column("followupTurns", sa.Integer(), nullable=True),
        sa.Column("followupChars", sa.Integer(), nullable=False),
        sa.Column("toolCount", sa.Integer(), nullable=True),
        sa.Column("placeboMemoryId", sa.Integer(), nullable=True),
        sa.Column("featureVersion", sa.Integer(), nullable=True),
        sa.Column("itemCount", sa.Integer(), server_default="0", nullable=False),
        sa.Column("labelledCount", sa.Integer(), server_default="0", nullable=False),
        sa.Column("eventUseful", sa.Boolean(), nullable=True),
        sa.Column("eventRelevant", sa.Boolean(), nullable=True),
        sa.Column("candidateIds", sa.JSON(), nullable=True),
        sa.Column("renderedIds", sa.JSON(), nullable=True),
        sa.Column("poolIds", sa.JSON(), nullable=True),
        sa.Column("featureIds", sa.JSON(), nullable=True),
        sa.Column("features", sa.JSON(), nullable=True),
        sa.Column("eventFeatures", sa.JSON(), nullable=True),
        sa.Column("contractVersion", sa.Integer(), nullable=True),
        sa.Column("memoryId", sa.Integer(), nullable=False),
        sa.Column("digestId", sa.Integer(), nullable=False),
        sa.Column("label", sa.String(length=32), nullable=True),
        sa.Column("evidenceCutoffAt", sa.String(), nullable=True),
        sa.Column("evidenceOptInAt", sa.String(), nullable=True),
        sa.Column("evidenceAsOfAt", sa.String(), nullable=True),
        sa.Column("evidenceFingerprint", sa.String(length=64), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("memoryChars", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "eventId", "judgeVersion", name="uq_memory_usefulness_judgement_eventId_judgeVersion"
        ),
    )
    op.create_index(
        "uq_memory_usefulness_owner_digest_version",
        "memory_usefulness_judgement",
        ["userId", "digestId", "judgeVersion"],
        unique=True,
    )
    op.create_index(
        "uq_memory_usefulness_owner_event_version",
        "memory_usefulness_judgement",
        ["userId", "eventId", "judgeVersion"],
        unique=True,
    )
    op.create_index(
        "ix_memory_usefulness_judgement_judgedAt",
        "memory_usefulness_judgement",
        ["judgedAt"],
        unique=False,
    )
    op.create_index(
        "ix_memory_usefulness_judgement_userId_judgedAt",
        "memory_usefulness_judgement",
        ["userId", "judgedAt"],
        unique=False,
    )
    op.create_index(
        "ix_memory_usefulness_judgement_userId_sessionId",
        "memory_usefulness_judgement",
        ["userId", "sessionId"],
        unique=False,
    )
    op.create_table(
        "memory_usefulness_label",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("judgementId", sa.Integer(), nullable=False),
        sa.Column("eventId", sa.Integer(), nullable=False),
        sa.Column("memoryId", sa.Integer(), nullable=False),
        sa.Column("presentedPosition", sa.Integer(), nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("eventTs", sa.String(), nullable=False),
        sa.Column("judgedAt", sa.String(), nullable=False),
        sa.Column("itemKind", sa.String(), nullable=False),
        sa.Column("rendered", sa.Boolean(), nullable=False),
        sa.Column("renderedRank", sa.Integer(), nullable=True),
        sa.Column("candidateRank", sa.Integer(), nullable=True),
        sa.Column("poolRank", sa.Integer(), nullable=True),
        sa.Column("renderedChars", sa.Integer(), nullable=True),
        sa.Column("contentChars", sa.Integer(), nullable=True),
        sa.Column("itemInclusionProb", sa.Float(), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("confidenceSource", sa.String(), nullable=True),
        sa.Column("evidenceVerified", sa.Boolean(), nullable=True),
        sa.Column("sampleStratum", sa.String(), nullable=True),
        sa.Column("label", sa.String(), nullable=True),
        sa.Column("rationale", sa.String(), nullable=True),
        sa.Column("tier", sa.String(), nullable=True),
        sa.Column("role", sa.String(), nullable=True),
        sa.Column("knowledgeType", sa.String(), nullable=True),
        sa.Column("ageBucket", sa.String(), nullable=True),
        sa.Column("rowClass", sa.String(), nullable=True),
        sa.Column("projectRelation", sa.String(), nullable=True),
        sa.Column("goldLabel", sa.String(), nullable=True),
        sa.Column("goldSource", sa.String(), nullable=True),
        sa.Column("goldAt", sa.String(), nullable=True),
        sa.Column("goldBy", sa.String(), nullable=True),
        sa.Column("crossModelChecked", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("crossModelLabel", sa.String(), nullable=True),
        sa.Column("crossModelAgreement", sa.Boolean(), nullable=True),
        sa.Column("crossModelJudgeVersion", sa.String(), nullable=True),
        sa.Column("taskRelevance", sa.String(), nullable=True),
        sa.Column("observedUse", sa.String(), nullable=True),
        sa.Column("coverageReason", sa.String(), nullable=True),
        sa.CheckConstraint(
            "\"coverageReason\" IS NULL OR \"coverageReason\" IN ('none', 'missing_task_context', 'missing_assistant_evidence', 'tool_names_only', 'empty_item', 'truncated_context', 'ambiguous_evidence')",
            name="ck_memory_usefulness_label_coverageReason",
        ),
        sa.CheckConstraint(
            "\"observedUse\" IS NULL OR \"observedUse\" IN ('used', 'not_observed', 'unknown')",
            name="ck_memory_usefulness_label_observedUse",
        ),
        sa.CheckConstraint(
            "\"taskRelevance\" IS NULL OR \"taskRelevance\" IN ('relevant', 'irrelevant', 'unknown')",
            name="ck_memory_usefulness_label_taskRelevance",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "judgementId", "memoryId", name="uq_memory_usefulness_label_judgementId_memoryId"
        ),
    )
    op.create_index(
        "ix_memory_usefulness_label_eventId", "memory_usefulness_label", ["eventId"], unique=False
    )
    op.create_index(
        "ix_memory_usefulness_label_memoryId", "memory_usefulness_label", ["memoryId"], unique=False
    )
    op.create_index(
        "ix_memory_usefulness_label_userId_judgedAt",
        "memory_usefulness_label",
        ["userId", "judgedAt"],
        unique=False,
    )
    op.create_table(
        "project_memory_source",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("project", sa.String(), nullable=False),
        sa.Column("sourceProject", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("submodulePath", sa.String(), nullable=True),
        sa.Column("branch", sa.String(), nullable=True),
        sa.Column("recallEnabled", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.Column("updatedAt", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_project_memory_source_userId_project_sourceProject",
        "project_memory_source",
        ["userId", "project", "sourceProject"],
        unique=True,
    )
    op.create_table(
        "session_memory",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("sessionContentId", sa.Integer(), nullable=True),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("sessionId", sa.String(), nullable=True),
        sa.Column("project", sa.String(), nullable=True),
        sa.Column("ts", sa.String(), nullable=False),
        sa.Column("role", sa.String(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embeddingModel", sa.String(), nullable=True),
        sa.Column("importance", sa.Float(), nullable=True),
        sa.Column("concepts", sa.JSON(), nullable=True),
        sa.Column("enrichedAt", sa.String(), nullable=False),
        sa.Column("tier", sa.String(), server_default="working", nullable=False),
        sa.Column("sourceIds", sa.JSON(), nullable=True),
        sa.Column("consolidatedAt", sa.String(), nullable=True),
        sa.Column("docPath", sa.String(), nullable=True),
        sa.Column("docHash", sa.String(), nullable=True),
        sa.Column("sourceSession", sa.String(), nullable=True),
        sa.Column("knowledgeType", sa.String(), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("reinforcements", sa.Integer(), server_default="0", nullable=False),
        sa.Column("lastReinforcedAt", sa.String(), nullable=True),
        sa.Column("lastDecayedAt", sa.String(), nullable=True),
        sa.Column("isLatest", sa.Boolean(), server_default="1", nullable=False),
        sa.Column("accessCount", sa.Integer(), server_default="0", nullable=False),
        sa.Column("lastAccessedAt", sa.String(), nullable=True),
        sa.Column("embedAttempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("embedNextAttemptAt", sa.String(), nullable=True),
        sa.Column("embedLastError", sa.String(), nullable=True),
        sa.Column("tvalid", sa.String(), nullable=True),
        sa.Column("tvalidEnd", sa.String(), nullable=True),
        sa.Column("supersededBy", sa.Integer(), nullable=True),
        sa.Column("dedupCheckedAt", sa.String(), nullable=True),
        sa.Column("originClass", sa.String(), nullable=True),
        sa.Column("sessionKind", sa.String(), nullable=True),
        sa.Column("agentReportAt", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_session_memory_embed_pending",
        "session_memory",
        ["embeddingModel", "embedNextAttemptAt"],
        unique=False,
    )
    op.create_index(
        "ix_session_memory_embeddingModel", "session_memory", ["embeddingModel"], unique=False
    )
    op.create_index(
        "ix_session_memory_userId_project", "session_memory", ["userId", "project"], unique=False
    )
    op.create_index(
        "ix_session_memory_userId_project_docPath",
        "session_memory",
        ["userId", "project", "docPath"],
        unique=False,
    )
    op.create_index(
        "ix_session_memory_userId_sessionId",
        "session_memory",
        ["userId", "sessionId"],
        unique=False,
    )
    op.create_index(
        "ix_session_memory_userId_tier", "session_memory", ["userId", "tier"], unique=False
    )
    op.create_index("ix_session_memory_userId_ts", "session_memory", ["userId", "ts"], unique=False)
    op.create_index(
        "uq_session_memory_sessionContentId", "session_memory", ["sessionContentId"], unique=True
    )
    op.create_table(
        "session_memory_chunk",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("memoryId", sa.Integer(), nullable=False),
        sa.Column("chunkIndex", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("embeddingModel", sa.String(), nullable=True),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("project", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_session_memory_chunk_memoryId", "session_memory_chunk", ["memoryId"], unique=False
    )
    op.create_index(
        "ix_session_memory_chunk_userId", "session_memory_chunk", ["userId"], unique=False
    )
    op.create_index(
        "uq_session_memory_chunk_memoryId_chunkIndex",
        "session_memory_chunk",
        ["memoryId", "chunkIndex"],
        unique=True,
    )
    op.create_table(
        "usefulness_settlement",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("eventId", sa.Integer(), nullable=False),
        sa.Column("evidenceVersion", sa.Integer(), nullable=False),
        sa.Column("snapshotSource", sa.String(), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("deferralReason", sa.String(), nullable=True),
        sa.Column("dueAt", sa.String(), nullable=False),
        sa.Column("claimNonce", sa.String(), nullable=True),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.Column("updatedAt", sa.String(), nullable=False),
        sa.Column("settledAt", sa.String(), nullable=True),
        sa.CheckConstraint(
            "state IN ('pending', 'claimed', 'started', 'settled', 'uncertain', 'abandoned')",
            name="ck_usefulness_settlement_state",
        ),
        sa.CheckConstraint(
            '"deferralReason" IS NULL OR "deferralReason" = \'awaiting_bounded_closure\'',
            name="ck_usefulness_settlement_deferralReason",
        ),
        sa.CheckConstraint(
            "\"snapshotSource\" IN ('consolidation', 'agent_idle')",
            name="ck_usefulness_settlement_snapshotSource",
        ),
        sa.CheckConstraint("attempts >= 0", name="ck_usefulness_settlement_attempts"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "userId",
            "eventId",
            "evidenceVersion",
            name="uq_usefulness_settlement_userId_eventId_evidenceVersion",
        ),
    )
    op.create_index(
        "ix_usefulness_settlement_state_dueAt",
        "usefulness_settlement",
        ["state", "dueAt"],
        unique=False,
    )
    op.create_table(
        "user_summarizer_config",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("task", sa.String(), nullable=False),
        sa.Column("ordinal", sa.Integer(), server_default="0", nullable=False),
        sa.Column("provider", sa.String(), server_default="anthropic", nullable=False),
        sa.Column("baseUrl", sa.String(), nullable=True),
        sa.Column("apiKey", sa.String(), nullable=True),
        sa.Column("apiKeyCiphertext", sa.String(), nullable=True),
        sa.Column("model", sa.String(), nullable=True),
        sa.Column("maxTokens", sa.Integer(), server_default="2048", nullable=False),
        sa.Column("keySource", sa.String(), server_default="raw", nullable=False),
        sa.Column("keyId", sa.String(), nullable=True),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.Column("updatedAt", sa.String(), nullable=True),
        sa.Column("extra", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("userId", "task", "ordinal", name="pk_user_summarizer_config"),
    )
    op.create_index(
        "ix_user_summarizer_config_userId_task_id",
        "user_summarizer_config",
        ["userId", "task", "id"],
        unique=True,
    )
    op.create_table(
        "memory_usefulness_backfill_item",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("runId", sa.String(), nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("primaryJudgementId", sa.Integer(), nullable=False),
        sa.Column("eventId", sa.Integer(), nullable=False),
        sa.Column("memoryId", sa.Integer(), nullable=False),
        sa.Column("digestId", sa.Integer(), nullable=False),
        sa.Column("sessionId", sa.String(), nullable=False),
        sa.Column("judgeModel", sa.String(length=200), nullable=False),
        sa.Column("evidenceFingerprint", sa.String(length=64), nullable=False),
        sa.Column("evidenceCutoffAt", sa.String(), nullable=False),
        sa.Column("evidenceOptInAt", sa.String(), nullable=False),
        sa.Column("evidenceAsOfAt", sa.String(), nullable=False),
        sa.Column("secondaryVersion", sa.String(length=80), nullable=False),
        sa.Column("secondaryOptInAt", sa.String(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("skipReason", sa.String(length=64), nullable=True),
        sa.Column("label", sa.String(length=32), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("reservationMicroUsd", sa.BigInteger(), nullable=False),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.Column("settledAt", sa.String(), nullable=True),
        sa.ForeignKeyConstraint(
            ["runId"], ["memory_usefulness_backfill_run.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_memory_backfill_item_runId", "memory_usefulness_backfill_item", ["runId"], unique=False
    )
    op.create_index(
        "ix_memory_backfill_item_userId",
        "memory_usefulness_backfill_item",
        ["userId"],
        unique=False,
    )
    op.create_index(
        "uq_memory_backfill_item_owner_primary_version",
        "memory_usefulness_backfill_item",
        ["userId", "primaryJudgementId", "secondaryVersion"],
        unique=True,
    )
    op.execute("ALTER TABLE session_memory ADD COLUMN embedding vector(384)")
    op.execute("ALTER TABLE session_memory_chunk ADD COLUMN embedding vector(384)")
    op.execute(
        "ALTER TABLE session_memory ADD COLUMN content_tsv tsvector "
        "GENERATED ALWAYS AS (to_tsvector('english', content)) STORED"
    )
    op.execute(
        "CREATE INDEX ix_session_memory_embedding_hnsw ON session_memory "
        "USING hnsw (embedding vector_cosine_ops)"
    )
    op.execute(
        "CREATE INDEX ix_session_memory_chunk_embedding_hnsw ON session_memory_chunk "
        "USING hnsw (embedding vector_cosine_ops)"
    )
    op.execute(
        "CREATE INDEX ix_session_memory_content_tsv ON session_memory USING gin (content_tsv)"
    )
    for statement in _PARTIAL_INDEXES:
        op.execute(statement)
    op.execute(
        "SELECT setval(pg_get_serial_sequence('memory_capture_turn', 'id'), "
        f"{_CAPTURE_TURN_SEQUENCE_FLOOR})"
    )
