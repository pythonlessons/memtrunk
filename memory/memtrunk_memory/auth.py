"""Who may call the standalone service: gateway bearer tokens and service-owned API keys.

Two credentials, for two kinds of caller. A gateway (or any trusted peer) presents a bearer token
from ``MEMORY_SERVICE_AUTH_TOKEN`` or the named ``MEMORY_SERVICE_AUTH_TOKENS`` list; it speaks for
whatever user it names. A standalone caller with no gateway in front presents a service API key
(``mk_...``) minted by ``python -m memtrunk_memory keys create``; that key is bound to one user
and a set of scopes, and is accepted only on ``/mcp`` and ``/v1/ingest``.

Tokens come from the environment only, never from a stored setting, so authentication does not
wait on a database read. Comparison is constant-time and never short-circuits across the configured
tokens. A presented or configured token that is not ASCII is refused, as the embedder does. A raw
key exists exactly once, in the return value of ``create_service_api_key``; only its sha256 and a
short prefix are stored, and neither a raw key nor a token is ever logged.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated, Final

from fastapi import Depends, Header, HTTPException

from .repositories import service_api_keys
from .repositories.service_api_keys import ServiceApiKeyRecord
from .shared.platform.clock import iso_after_seconds, now_iso
from .shared.platform.engine import get_memory_sessionmaker
from .shared.platform.logs import logger
from .shared.settings import get_memory_settings, parse_service_auth_tokens

KEY_PREFIX: Final = "mk_"
SCOPE_MCP: Final = "mcp"
SCOPE_INGEST: Final = "ingest"
KEY_SCOPES: Final = (SCOPE_MCP, SCOPE_INGEST)
LEGACY_TOKEN_NAME: Final = "default"
USER_HEADER: Final = "X-Memory-User-Id"

_DISPLAY_PREFIX_CHARS: Final = len(KEY_PREFIX) + 8
_LAST_USED_RESOLUTION_SEC: Final = 60


@dataclass(frozen=True, slots=True)
class CreatedServiceApiKey:
    """The one moment a raw key is visible: hand it to its owner and drop it."""

    key: str
    record: ServiceApiKeyRecord


@dataclass(frozen=True, slots=True)
class Caller:
    """Who the credential vouches for. ``user_id`` is None for a gateway token that did not name a
    user (the route's body names one); ``api_key_id`` is set only for a service API key."""

    credential: str
    user_id: str | None
    api_key_id: int | None = None


def _hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def configured_tokens() -> dict[str, str]:
    """Every configured gateway token by name: the legacy single token first, then the named list."""
    settings = get_memory_settings()
    tokens = parse_service_auth_tokens(settings.memory_service_auth_tokens.get_secret_value())
    if legacy := settings.memory_service_auth_token:
        tokens = {LEGACY_TOKEN_NAME: legacy, **tokens}
    return tokens


def warn_unusable_tokens() -> None:
    """Warn about a configured token that no request can use. The line never holds a value."""
    settings = get_memory_settings()
    named = parse_service_auth_tokens(settings.memory_service_auth_tokens.get_secret_value())
    for setting, values in (
        ("MEMORY_SERVICE_AUTH_TOKEN", [settings.memory_service_auth_token]),
        ("MEMORY_SERVICE_AUTH_TOKENS", list(named.values())),
    ):
        if not all(value.isascii() for value in values):
            logger.warn(
                f"{setting} holds a token that is not ASCII. The service refuses that token"
            )


def _bearer(authorization: str | None) -> str:
    """The presented bearer value, or "" when there is none or it is not ASCII."""
    scheme, _, token = (authorization or "").partition(" ")
    # Test before the strip, because strip() also removes NEL and NBSP.
    return token.strip() if scheme.lower() == "bearer" and token.isascii() else ""


def match_token(provided: str, tokens: dict[str, str]) -> str | None:
    """The name of the token equal to *provided*, comparing against all of them in constant time.
    *provided* is ASCII, so a configured token that is not ASCII never equals it."""
    matched = None
    for name, token in tokens.items():
        # An environment byte that is not UTF-8 arrives as a lone surrogate. It must not raise.
        if hmac.compare_digest(provided.encode("utf-8"), token.encode("utf-8", "surrogatepass")):
            matched = name
    return matched


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail="invalid memory service credential",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_service_token(authorization: Annotated[str | None, Header()] = None) -> str:
    """Dependency for every gateway-only route: 503 while no token is configured, 401 for a missing
    or wrong one. Returns the matched token's name."""
    if not (tokens := configured_tokens()):
        raise HTTPException(status_code=503, detail="memory service auth token not configured")
    if (name := match_token(_bearer(authorization), tokens)) is None:
        raise _unauthorized()
    return name


async def create_service_api_key(
    *, user_id: str, name: str | None = None, scopes: tuple[str, ...] = KEY_SCOPES
) -> CreatedServiceApiKey:
    """Mint a key for *user_id*; the raw value is in the result and nowhere else."""
    if not user_id.strip():
        raise ValueError("user_id must not be empty")
    if not scopes or set(scopes) - set(KEY_SCOPES):
        raise ValueError(f"scopes must be a non-empty subset of {list(KEY_SCOPES)}")
    raw = f"{KEY_PREFIX}{secrets.token_urlsafe(32)}"
    record = await service_api_keys.insert(
        get_memory_sessionmaker(),
        name=(name or user_id).strip(),
        key_prefix=raw[:_DISPLAY_PREFIX_CHARS],
        key_hash=_hash_key(raw),
        user_id=user_id.strip(),
        scopes=sorted(set(scopes)),
        created_at=now_iso(),
    )
    return CreatedServiceApiKey(raw, record)


async def list_service_api_keys() -> list[ServiceApiKeyRecord]:
    return await service_api_keys.list_all(get_memory_sessionmaker())


async def revoke_service_api_key(key_id: int) -> bool:
    return await service_api_keys.revoke(get_memory_sessionmaker(), key_id, revoked_at=now_iso())


async def resolve_service_api_key(raw: str) -> ServiceApiKeyRecord | None:
    """The live (unrevoked) key *raw* names, or None. Stamps ``lastUsedAt`` at minute resolution."""
    if not raw.startswith(KEY_PREFIX):
        return None
    sm = get_memory_sessionmaker()
    if (record := await service_api_keys.find_active_by_hash(sm, _hash_key(raw))) is None:
        return None
    await service_api_keys.touch(
        sm,
        record.id,
        now=now_iso(),
        stale_before=iso_after_seconds(-_LAST_USED_RESOLUTION_SEC),
    )
    return record


def caller_for(scope: str) -> Callable[..., Awaitable[Caller]]:
    """Dependency for the routes a standalone caller may reach: a gateway token (which may name its
    user in ``X-Memory-User-Id``) or a service API key carrying *scope*."""

    async def resolve(
        authorization: Annotated[str | None, Header()] = None,
        x_memory_user_id: Annotated[str | None, Header()] = None,
    ) -> Caller:
        if not (provided := _bearer(authorization)):
            raise _unauthorized()
        if (name := match_token(provided, configured_tokens())) is not None:
            return Caller(name, (x_memory_user_id or "").strip() or None)
        if (record := await resolve_service_api_key(provided)) is None:
            raise _unauthorized()
        if scope not in record.scopes:
            raise HTTPException(status_code=403, detail=f"service API key lacks the {scope} scope")
        return Caller(f"key:{record.id}", record.user_id, record.id)

    return resolve


mcp_caller = Depends(caller_for(SCOPE_MCP))
ingest_caller = Depends(caller_for(SCOPE_INGEST))
