"""The request and response models of the admin operations, as the memory service validates them.

The gateway declares its own copies for its OpenAPI surface; the gateway's wire contract test
compares the two so a drift fails a test instead of a request. Bounds are repeated on purpose.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    StringConstraints,
    field_validator,
    model_serializer,
)
from pydantic_core import PydanticCustomError

from ..repositories.fallback_summarizer import DEFAULT_DAILY_CAP_USD, MAX_DAILY_CAP_USD
from ..shared.extensions import get_labels
from ..shared.runtime_config import get_settings

K_ABOVE_MAXIMUM: Final = "k_above_maximum"
ExactKey = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=4096)]
JudgePromptVersion = Annotated[str, StringConstraints(max_length=96, pattern=r"^[A-Za-z0-9._:-]+$")]


class EmbedderConnectionTestBody(BaseModel):
    url: str = Field(min_length=1, max_length=500)
    authToken: str | None = Field(default=None, max_length=500)


class DedupSweepBody(BaseModel):
    # extra="forbid" is a safety gate, not tidiness: an ignored unknown key means a body of
    # {"dry_run": true} falls through to the DESTRUCTIVE branch having asked for a preview.
    model_config = ConfigDict(extra="forbid")

    userId: str
    dryRun: bool = True
    project: str | None = None
    afterId: int | None = Field(default=None, ge=0, le=2147483647)


class PurgeUserBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dryRun: bool = False


class ArchiveExportBody(BaseModel):
    """Which archive rows to stream, and how many. Every field is optional, and no filter means all."""

    model_config = ConfigDict(extra="forbid")

    userId: str | None = Field(default=None, min_length=1, max_length=256)
    project: str | None = Field(default=None, min_length=1, max_length=4096)
    archivedSince: str | None = Field(default=None, min_length=10, max_length=40)
    archivedUntil: str | None = Field(default=None, min_length=10, max_length=40)
    pageSize: int = Field(default=200, ge=1, le=500)
    maxRows: int = Field(default=50_000, ge=1, le=200_000)


class SettingsPutBody(BaseModel):
    """Keys already validated by the gateway, with every reset key present as an explicit None."""

    updates: dict[str, Any]
    resetKeys: list[str] = Field(default_factory=list)


class ProjectSessionsQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project: ExactKey

    @field_validator("project")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("project must not be blank")
        return value


class ProjectSessionsDeleteRequest(ProjectSessionsQuery):
    sessionIds: Annotated[list[ExactKey], Field(min_length=1, max_length=200)]

    @field_validator("sessionIds")
    @classmethod
    def valid_sessions(cls, values: list[str]) -> list[str]:
        if any(not value.strip() or value == "(none)" for value in values):
            raise ValueError("sessionIds must name non-empty, non-NULL sessions")
        return list(dict.fromkeys(values))


class ProjectSessionInventoryItem(BaseModel):
    sessionId: str
    rowCount: int
    firstTs: str
    lastTs: str
    tierCounts: dict[str, int]
    originClassCounts: dict[str, int]
    sessionKindCounts: dict[str, int]


class ProjectSessionsResponse(BaseModel):
    project: str
    sessions: list[ProjectSessionInventoryItem]
    nullSessionRows: int
    truncated: bool


class ExportedMemory(BaseModel):
    id: int
    sessionId: str | None
    project: str | None
    ts: str
    tier: str
    role: str
    content: str
    importance: float | None
    concepts: list[JsonValue] | None
    knowledgeType: str | None
    confidence: float | None
    isLatest: bool
    tvalid: str | None
    tvalidEnd: str | None
    originClass: str | None
    sessionKind: str | None


class MemoryOwnerExport(BaseModel):
    formatVersion: Literal[1]
    exportedAt: datetime
    scope: Literal["owned-session-memory"]
    complete: Literal[True]
    rowCount: int
    excludedDomains: list[str]
    memories: list[ExportedMemory]


class SubjectQuery(BaseModel):
    userId: str | None = None


class RecallQuery(BaseModel):
    query: str
    k: int | None = Field(default=None, ge=1, le=50)
    tiers: str | None = None
    project: str | None = None
    userId: str | None = None


class BrowseMemoriesQuery(BaseModel):
    tier: str | None = None
    knowledgeType: str | None = None
    project: str | None = None
    q: str | None = None
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0)
    userId: str | None = None


class BrowseEntitiesQuery(BaseModel):
    type: str | None = None
    q: str | None = None
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0)
    userId: str | None = None


class EntityGraphQuery(BaseModel):
    entity: str
    userId: str | None = None


class OverviewBody(BaseModel):
    """The subject the overview targets and the Deep memory project sets the gateway owns."""

    model_config = ConfigDict(extra="forbid")

    userId: str | None = None
    deepEnabledProjects: list[str]
    deepDisabledProjects: list[str]


class UsefulnessLabelsQuery(BaseModel):
    days: int = Field(default=30, ge=1)
    label: str | None = None
    itemKind: str | None = None
    tier: str | None = None
    role: str | None = None
    gold: Literal["any", "set", "unset"] = "any"
    cursor: int | None = None
    limit: int = Field(default=50, ge=1, le=200)


class UsefulnessGoldUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    goldLabel: str
    source: Literal["correction", "review"]

    @field_validator("goldLabel")
    @classmethod
    def closed_label(cls, value: str) -> str:
        if value not in get_labels():
            raise ValueError("Unknown gold label")
        return value


class UsefulnessReviewQuery(BaseModel):
    limit: int = Field(default=10, ge=1, le=50)


class UsefulnessExportQuery(BaseModel):
    days: int = Field(default=30, ge=1)
    includeContent: bool = False
    dataset: Literal["training-v1"] | None = None
    primaryJudgeVersion: str | None = None
    trainingConsent: bool = False
    contract: str | None = None
    limits: str | None = None
    provenance: str | None = None
    strata: str | None = None


class UsefulnessSettingsQuery(BaseModel):
    """``enabledAt`` is the caller's own consent timestamp, a gateway column the gateway passes in."""

    enabledAt: str | None = None


class UsefulnessDaysQuery(BaseModel):
    days: int = Field(default=30, ge=1)
    judgePromptVersion: JudgePromptVersion | None = None


class UsefulnessStatsQuery(BaseModel):
    days: int = Field(default=30, ge=1)
    configFingerprint: str | None = None
    judgePromptVersion: JudgePromptVersion | None = None


class UsefulnessCrosscheckResult(BaseModel):
    id: int
    primaryJudgementId: int
    eventId: int
    memoryId: int
    digestId: int
    primaryVersion: str
    crosscheckVersion: str
    taxonomyVersion: int
    primaryModel: str
    secondaryModel: str
    judgedAt: str
    status: Literal["judged", "invalid_output"]
    secondaryLabel: (
        Literal[
            "contradicted", "harmful_stale", "used", "relevant_unused", "irrelevant", "unjudgeable"
        ]
        | None
    )
    confidence: float | None
    agreement: bool | None


class UsefulnessCrosschecksResponse(BaseModel):
    crosschecks: list[UsefulnessCrosscheckResult]


class UsefulnessCrosschecksQuery(BaseModel):
    limit: int = Field(default=50, ge=1, le=100)


class McpRecallArgs(BaseModel):
    query: str = Field(min_length=1)
    project: str | None = None
    tiers: list[str] | None = None
    k: int | None = Field(default=None, ge=1, le=200)
    max_chars: int | None = Field(default=None, ge=200, le=8000)
    session_id: str | None = None
    own_rows_only: bool = False

    @field_validator("k")
    @classmethod
    def k_is_within_the_host_maximum(cls, value: int | None) -> int | None:
        """The static limit 200 is the upper bound of ``memory_mcp_max_k``. The host maximum is
        the setting, which the tool schema advertises."""
        if value is not None and value > (limit := get_settings().memory_mcp_max_k):
            raise PydanticCustomError(
                K_ABOVE_MAXIMUM,
                "k is above {limit}, the largest k that memory_recall accepts. "
                "MEMORY_MCP_MAX_K sets this limit",
                {"limit": limit},
            )
        return value


class McpEntity(BaseModel):
    name: str
    entity_type: str | None = None


class McpRememberArgs(BaseModel):
    content: str = Field(min_length=1)
    project: str | None = None
    kind: Literal["semantic", "procedural", "episodic", "working", "knowledge"] | None = None
    tier: Literal["semantic", "procedural", "episodic", "working", "knowledge"] | None = None
    summary: str | None = None
    knowledge_type: str | None = None
    concepts: list[str] = Field(default_factory=list)
    entities: list[str | McpEntity] = Field(default_factory=list)
    session_id: str | None = None


class McpEntitiesArgs(BaseModel):
    project: str | None = None
    query: str | None = None
    entity_type: str | None = None
    limit: int = Field(default=50, ge=1, le=200)


class McpGraphArgs(BaseModel):
    entity: str | None = None
    center: str | None = None
    project: str | None = None
    limit: int = Field(default=60, ge=1, le=200)


class McpStatusArgs(BaseModel):
    project: str | None = None


class McpCaptureTurnItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=200_000)
    ts: str | None = None
    turn_id: str | None = Field(default=None, max_length=128)


class McpCaptureTurnArgs(BaseModel):
    session_id: str = Field(min_length=1, max_length=256)
    project: str | None = Field(default=None, max_length=512)
    turns: list[McpCaptureTurnItem] = Field(min_length=1, max_length=50)


class McpConsolidateArgs(BaseModel):
    session_id: str = Field(min_length=1, max_length=256)
    project: str | None = Field(default=None, max_length=512)
    wait: bool = False


class _McpCall(BaseModel):
    """One tool call: the tool's arguments plus the id of the proxy key that made it, which only the
    gateway knows and the audit row records."""

    apiKeyId: str | None = None


class McpRecallCall(_McpCall):
    arguments: McpRecallArgs


class McpRememberCall(_McpCall):
    arguments: McpRememberArgs


class McpEntitiesCall(_McpCall):
    arguments: McpEntitiesArgs


class McpGraphCall(_McpCall):
    arguments: McpGraphArgs


class McpStatusCall(_McpCall):
    arguments: McpStatusArgs


class McpCaptureTurnCall(_McpCall):
    arguments: McpCaptureTurnArgs


class McpConsolidateCall(_McpCall):
    arguments: McpConsolidateArgs


class IngestTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    ts: str | None = None
    turn_id: str | None = None
    model: str | None = None
    tool_uses: list[dict[str, Any]] | None = None


class IngestEntity(BaseModel):
    name: str
    entity_type: str | None = None


class IngestBody(BaseModel):
    """The ingest request as the gateway validated it, plus the two facts only the gateway knows: the
    project already folded to its canonical form, whether capture consent allows the write, and the id
    of the proxy key that made the call."""

    project: str | None = None
    session_id: str | None = None
    turns: list[IngestTurn]
    remember: bool = False
    tier: Literal["working", "episodic", "semantic", "procedural", "knowledge"] = "semantic"
    knowledge_type: str | None = None
    concepts: list[str] = Field(default_factory=list)
    entities: list[IngestEntity] = Field(default_factory=list)
    captureAllowed: bool
    apiKeyId: str | None = None


class ProjectShareBody(BaseModel):
    project: str
    state: Literal["on", "off"]


class ProjectShareFanOutBody(BaseModel):
    oldProject: str
    newProject: str


class ProjectDeleteBody(BaseModel):
    """``project`` is a canonical key, or ``(none)`` for the null-project bucket."""

    project: str


class ProjectSourceAddBody(BaseModel):
    project: str
    sourceProject: str


class ProjectSourceRecallBody(BaseModel):
    project: str
    sourceProject: str
    state: Literal["on", "off"]


class SummarizerResolvedCandidate(BaseModel):
    """One candidate as a resolver config: the gateway has already materialised a gateway-coupled key
    into the concrete endpoint it stands for. ``apiKeyProvided`` says whether the request carried an
    apiKey of its own, which decides whether a test may fall back on the stored one."""

    id: str | None = None
    provider: str
    keySource: str = "raw"
    baseUrl: str | None = None
    model: str | None = None
    maxTokens: int = 2048
    apiKey: str | None = None
    keyId: str | None = None
    apiKeyProvided: bool = False
    ownerScoped: bool = False


class SummarizerRowCandidate(BaseModel):
    """One candidate as the repository stores it. ``apiKey`` is None to keep the stored key, an
    empty string to clear it, or a value to seal."""

    id: str | None = None
    keySource: str
    provider: str
    baseUrl: str | None = None
    model: str | None = None
    maxTokens: int
    keyId: str | None = None
    apiKey: str | None = None
    ownerScoped: bool = False


class SummarizerPutBody(BaseModel):
    task: str
    candidates: list[SummarizerRowCandidate]


class SummarizerTestBody(BaseModel):
    task: str
    candidate: SummarizerResolvedCandidate


class SummarizerTestResponse(BaseModel):
    ok: bool
    message: str
    latencyMs: int | None = None


class SummarizerCrosscheckBody(BaseModel):
    candidate: SummarizerResolvedCandidate


class DigestAvailabilityBody(BaseModel):
    """Which users an LLM digest summarizer can serve (and, on request, whether one serves an
    org-wide default). At most as many ids as one bulk grant may name."""

    model_config = ConfigDict(extra="forbid")

    userIds: list[str] = Field(max_length=250)
    orgDefault: bool = False


class DigestAvailabilityResponse(BaseModel):
    users: dict[str, bool]
    orgDefault: bool


class MaskedSummarizerCandidate(BaseModel):
    id: str
    userId: str
    task: str
    ordinal: int
    provider: str
    keySource: str
    baseUrl: str | None
    model: str | None
    maxTokens: int
    keyId: str | None
    apiKeyConfigured: bool
    updatedAt: str | None


class SummarizerTaskResponse(BaseModel):
    task: str
    candidates: list[MaskedSummarizerCandidate]


class SummarizerConfigsResponse(BaseModel):
    configs: list[SummarizerTaskResponse]
    fallbackAvailable: bool
    fallbackModel: str | None


class FallbackSummarizerPutBody(BaseModel):
    """The instance fallback as a master admin saves it. ``apiKey`` is write-only: absent keeps the
    stored key, null or an empty string clears it, a value is sealed. The gateway has already
    resolved a "provider-key" source into the concrete endpoint, as it does for a candidate."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str = Field(min_length=1)
    baseUrl: str | None = None
    keySource: Literal["raw", "provider-key"] = "raw"
    keyId: str | None = None
    apiKey: str | None = None
    enabled: bool = True
    dailyCapUsd: float = Field(default=DEFAULT_DAILY_CAP_USD, ge=0, le=MAX_DAILY_CAP_USD)

    @model_serializer(mode="wrap")
    def _drop_unsent_key(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Keep "absent" distinct from null once the dispatcher dumps the validated body."""
        dumped = handler(self)
        if "apiKey" not in self.model_fields_set:
            dumped.pop("apiKey")
        return dumped


class FallbackSummarizerResponse(BaseModel):
    """The fallback as the console may see it: ``apiKeyConfigured``, never the key."""

    configured: bool
    provider: str | None
    baseUrl: str | None
    model: str | None
    keySource: str | None
    keyId: str | None
    apiKeyConfigured: bool
    enabled: bool
    dailyCapUsd: float
    updatedAt: str | None
    updatedBy: str | None
