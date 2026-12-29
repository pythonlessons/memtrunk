"""The JSON bodies of the service's ``/v1`` routes that carry no dataclass wire of their own.

``recall``, ``live-sessions``, ``hop`` and ``ingest`` already speak ``shared/memory_service_wire``.
The rest (capture, document sync, the identity mirror, the gateway policy, the alert outbox)
exchange memory's plain domain types, so each gets a strict pydantic mirror here: unknown keys are
refused rather than dropped, because a key the service silently ignored is a field a caller thinks
it set. ``StoreEndpointBody`` is the exception: it ignores unknown keys.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .repositories.events import MemoryEventRecord
from .shared.capture import CaptureExcerpt, CaptureTurn, DocSyncRow
from .shared.gateway_policy import GatewayPolicy
from .shared.principal import OrgSnapshot, PrincipalSnapshot, ProjectStateSnapshot


# Generous multiples of what the gateway sends (8 rows of 600 characters): admission still reports
# ``over_cap`` and re-cuts, while a body far beyond any honest caller is refused at the edge.
_ID_MAX = 512
_TS_MAX = 64
_TOOL_MAX = 64
_EXCERPT_TEXT_MAX = 8000
_EXCERPTS_MAX = 64


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CaptureTurnBody(_Strict):
    capture_key: str
    ts: str
    user_id: str
    role: str
    content: str
    project: str | None = None
    session_id: str | None = None
    agent_id: str | None = None
    tool_uses: str | None = None
    session_kind: str | None = None
    origin_class: str | None = None
    correlation_id: str | None = None
    retention_exempt: bool = False

    def to_turn(self) -> CaptureTurn:
        return CaptureTurn(**self.model_dump())


class CaptureBody(_Strict):
    turns: list[CaptureTurnBody]


class ToolExcerptBody(_Strict):
    user_id: str = Field(max_length=_ID_MAX)
    ts: str = Field(max_length=_TS_MAX)
    tool: str = Field(max_length=_TOOL_MAX)
    excerpt: str = Field(max_length=_EXCERPT_TEXT_MAX)
    project: str | None = Field(default=None, max_length=_ID_MAX)
    session_id: str | None = Field(default=None, max_length=_ID_MAX)
    agent_id: str | None = Field(default=None, max_length=_ID_MAX)
    parent_agent_id: str | None = Field(default=None, max_length=_ID_MAX)
    correlation_id: str | None = Field(default=None, max_length=_ID_MAX)
    is_error: bool = False
    omitted_chars: int = 0

    def to_excerpt(self) -> CaptureExcerpt:
        return CaptureExcerpt(**self.model_dump())


class CaptureExcerptsBody(_Strict):
    excerpts: list[ToolExcerptBody] = Field(max_length=_EXCERPTS_MAX)


class DocSyncRowBody(_Strict):
    user_id: str
    project: str | None
    doc_path: str
    kind: str
    content: str | None
    doc_hash: str | None
    source_session: str | None
    ts: str

    def to_row(self) -> DocSyncRow:
        return DocSyncRow(**self.model_dump())


class DocSyncBody(_Strict):
    rows: list[DocSyncRowBody]


class ProjectStateBody(_Strict):
    project: str
    enabled: bool
    injectDisabled: bool
    captureEnabled: bool
    deepMemoryEnabled: bool
    deepMemoryDisabled: bool
    judgeAdminValue: str | None = None
    judgeGrantedAt: str | None = None
    judgeEnabled: bool = False
    judgeDisabled: bool = False


class PrincipalBody(_Strict):
    """A principal as the gateway mirrors it. ``userId`` comes from the path; a body that names a
    different one is a caller bug the route refuses."""

    userId: str | None = None
    enabled: bool
    approvedAt: str | None
    role: str
    orgId: str | None
    memoryEnabled: bool
    memorySelfEnabled: bool
    memoryAdminEnabled: bool
    sessionContentOptIn: bool
    captureUnattributedEnabled: bool
    agentMemoryOptInAt: str | None
    usefulnessJudgeOptInAt: str | None
    usefulnessJudgeEnabledAt: str | None
    usefulnessCrosscheckOptInAt: str | None
    usefulnessJudgeEnabled: bool
    summarizerFallbackAllowed: bool = False
    links: dict[str, str] = Field(default_factory=dict)
    projects: list[ProjectStateBody] = Field(default_factory=list)
    memoryGrants: dict[str, Any] = Field(default_factory=dict)
    memorySelf: dict[str, Any] = Field(default_factory=dict)

    def to_snapshot(self, user_id: str) -> PrincipalSnapshot:
        fields = self.model_dump(exclude={"userId", "projects", "links"})
        return PrincipalSnapshot(
            userId=user_id,
            links=dict(self.links),
            projects=tuple(ProjectStateSnapshot(**p.model_dump()) for p in self.projects),
            **fields,
        )


class OrgBody(_Strict):
    memoryEnabled: bool
    active: bool
    memoryDefaults: dict[str, Any] = Field(default_factory=dict)

    def to_snapshot(self, org_id: str) -> OrgSnapshot:
        return OrgSnapshot(orgId=org_id, **self.model_dump())


class PruneBody(_Strict):
    user_ids: list[str]
    org_ids: list[str]


class PolicyBody(_Strict):
    sessionCaptureEnabled: bool
    priceOverrides: dict[str, dict[str, dict[str, float]]] = Field(default_factory=dict)

    def to_policy(self) -> GatewayPolicy:
        return GatewayPolicy(self.sessionCaptureEnabled, self.priceOverrides)


class AckBody(_Strict):
    ids: list[int]


class ProjectSourceDeclarationBody(_Strict):
    """A submodule source a gateway session observed, declared for one user's project."""

    user_id: str
    project: str
    source_project: str
    submodule_path: str | None = None
    branch: str | None = None


class StoreEndpointBody(BaseModel):
    """Not strict: the store-endpoint route ignores a key that it does not know."""

    user_id: str
    task: str
    candidate_id: str
    provider: str
    base_url: str | None
    api_key: str


def event_to_wire(event: MemoryEventRecord) -> dict[str, Any]:
    return {
        "id": event.id,
        "kind": event.kind,
        "severity": event.severity,
        "audience": event.audience,
        "subject_user_id": event.subject_user_id,
        "title": event.title,
        "message": event.message,
        "link": event.link,
        "metadata": event.metadata,
        "dedupe_key": event.dedupe_key,
    }


class BackfillOwnerBody(_Strict):
    user_id: str


class BackfillExecuteBody(_Strict):
    """One owned historical case to measure. The plan arrives as the raw manifest the owner
    approved; the service decodes and checks it itself, so the gateway holds no plan rules."""

    user_id: str
    manifest: dict[str, Any]
    primary_id: int
    approved_hash: str
    approved_cases: int
    approved_attempts: int
    approved_deadline_seconds: int
    approved_estimated_usd: float
