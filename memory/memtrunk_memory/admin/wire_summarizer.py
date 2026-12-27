"""The request and response models of the summarizer operations. ``wire`` imports them again."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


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
    empty string to clear it, or a value to seal. None keeps a key only when the candidate stays
    ``raw`` with the same ``provider`` and ``baseUrl``. For a candidate that stays ``raw`` and holds
    a key, None with another ``provider`` or ``baseUrl`` is refused."""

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
    """``expectedVersion`` is the ``version`` that the list gave. None writes without the check."""

    task: str
    candidates: list[SummarizerRowCandidate]
    expectedVersion: str | None = None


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
    version: str
    candidates: list[MaskedSummarizerCandidate]


class SummarizerConfigsResponse(BaseModel):
    configs: list[SummarizerTaskResponse]
    fallbackAvailable: bool
    fallbackModel: str | None
