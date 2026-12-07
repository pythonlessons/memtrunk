"""The shapes every admin operation exchanges with its caller."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class MemoryActor(BaseModel):
    """Who is calling, as the gateway resolved it. Authentication stays gateway-side; this carries only
    what an operation needs to scope its data and re-check its own invariants."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    v: Literal[1] = 1
    user_id: str
    role: str
    org_id: str | None = None
    email: str | None = None
    auth_enabled: bool
    can_read_all: bool
    is_master_admin: bool
    read_only: bool
    impersonating: bool
    impersonator_id: str | None = None
    request_path: str | None = None


@dataclass(frozen=True, slots=True)
class AdminCall:
    """The wire-level parameters of one invocation, already validated against the operation's models."""

    path: Mapping[str, Any] = field(default_factory=dict)
    query: Mapping[str, Any] = field(default_factory=dict)
    body: Mapping[str, Any] = field(default_factory=dict)


class MemoryAdminError(Exception):
    """A domain failure the gateway renders as an HTTP error: status, detail and any response headers."""

    def __init__(
        self, status_code: int, detail: Any, headers: Mapping[str, str] | None = None
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.headers = dict(headers) if headers else None


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """One audit row the gateway writes on memory's behalf. Memory never sees the client address."""

    action: str
    target_type: str
    target_id: str | None = None
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class AdminResult:
    body: dict[str, Any]
    audit: tuple[AuditEvent, ...] = ()


@dataclass(frozen=True, slots=True)
class AdminBinary:
    body: bytes
    media_type: str
    headers: dict[str, str]
    audit: tuple[AuditEvent, ...] = ()


@dataclass(frozen=True, slots=True)
class AdminStream:
    """A response the gateway relays chunk by chunk. Everything that can fail (policy, validation, the
    counts the audit row carries) is settled before the stream is returned. ``release`` frees what the
    stream holds and is safe to call more than once; the caller runs it when the response is done or
    never starts."""

    chunks: AsyncIterator[bytes]
    media_type: str
    headers: dict[str, str]
    audit: tuple[AuditEvent, ...] = ()
    release: Callable[[], None] | None = None


Kind = Literal["json", "binary", "stream"]
