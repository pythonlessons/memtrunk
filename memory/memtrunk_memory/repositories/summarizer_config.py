"""Repository for UserSummarizerConfig rows (per-user, per-task memory-summarizer LLM config).

Each (user, task) config is an ORDERED CHAIN of candidates (one row per ``ordinal``)
with runtime failover — the read/write surface is chain-shaped: ``get_chain``/
``get_chain_raw`` return ordinal-ordered lists, ``upsert_chain`` replaces a task's whole
chain atomically.

Each chain also has a version (``_chain_version``). A write can name the version that it replaces.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any, cast
from uuid import uuid4

from sqlalchemy import and_, delete, false, func, select, text, update
from sqlalchemy.engine import CursorResult, Row
from sqlalchemy.ext.asyncio import AsyncSession

from . import fallback_summarizer
from ..shared.endpoint_cipher import (
    EndpointCipherError,
    endpoint_cipher,
    require_endpoint_cipher,
)
from ..shared.platform import clock
from ..shared.platform.logs import logger
from ..shared.models import UserSummarizerConfig


class InvalidCandidateIdentity(ValueError):
    """A submitted identity is not current and owned, or appears more than once."""


class StaleChainVersion(ValueError):
    """The chain changed after the caller read the version that the write names."""


class EndpointKeyRequired(ValueError):
    """A write changes the endpoint of a candidate and would keep the stored key."""


def _has_key(row: UserSummarizerConfig | Row[Any]) -> bool:
    return bool(row.apiKeyCiphertext or row.apiKey)


def _open_key(row: UserSummarizerConfig) -> str | None:
    """The endpoint key in clear: the sealed copy when there is one, else the legacy plaintext.

    A ciphertext that cannot be opened (secret unset, rotated or malformed) reads as no key, so
    the candidate is unresolvable and skipped rather than called with a wrong credential."""
    if row.apiKeyCiphertext:
        try:
            return require_endpoint_cipher().decrypt(row.apiKeyCiphertext)
        except EndpointCipherError:
            logger.warn("[MemorySummarizer] a stored endpoint key cannot be opened; candidate skipped")
            return None
    return row.apiKey


def _masked_dict(row: UserSummarizerConfig | Row[Any]) -> dict[str, Any]:
    """Serialize a single candidate for API-facing reads — apiKey is never
    included, only its presence."""
    return {
        "id": row.id,
        "userId": row.userId,
        "task": row.task,
        "ordinal": row.ordinal,
        "provider": row.provider,
        "baseUrl": row.baseUrl,
        "model": row.model,
        "maxTokens": row.maxTokens,
        "keySource": row.keySource,
        "keyId": row.keyId,
        "apiKeyConfigured": _has_key(row),
        "updatedAt": row.updatedAt,
    }


def _chain_version(rows: Sequence[UserSummarizerConfig | Row[Any]]) -> str:
    """A hash of one chain: the masked view of *rows* in ordinal order, and the revision of each.

    The revision is random per write, so a change of the key alone gives a new version. The masked
    view covers a change that sets no revision, as in ``materialise_row``. No key goes in. A row
    stored before the revision has none, so its version stays the same until it changes."""
    state = [[_masked_dict(row), (row.extra or {}).get("revision")] for row in rows]
    return hashlib.sha256(json.dumps(state).encode()).hexdigest()


def _raw_dict(row: UserSummarizerConfig) -> dict[str, Any]:
    return {
        "id": row.id,
        "userId": row.userId,
        "task": row.task,
        "ordinal": row.ordinal,
        "provider": row.provider,
        "baseUrl": row.baseUrl,
        "apiKey": _open_key(row),
        "model": row.model,
        "maxTokens": row.maxTokens,
        "keySource": row.keySource,
        "keyId": row.keyId,
        "ownerScoped": bool((row.extra or {}).get("ownerScoped")),
        "createdAt": row.createdAt,
        "updatedAt": row.updatedAt,
    }


async def get_chain(session: AsyncSession, user_id: str, task: str) -> list[dict[str, Any]]:
    """Return the masked, API-facing candidate chain for a user's task, ordered
    by ordinal (empty list if unset).

    Never includes the raw apiKey — callers get apiKeyConfigured (bool) instead.
    """
    result = await session.execute(
        select(UserSummarizerConfig)
        .where(UserSummarizerConfig.userId == user_id, UserSummarizerConfig.task == task)
        .order_by(UserSummarizerConfig.ordinal)
    )
    return [_masked_dict(row) for row in result.scalars()]


async def get_chain_raw(session: AsyncSession, user_id: str, task: str) -> list[dict[str, Any]]:
    """Return the full candidate chain including raw apiKeys, ordered by ordinal.

    Internal use only (the summarizer resolver) — never expose these dicts
    through an API response.
    """
    result = await session.execute(
        select(UserSummarizerConfig)
        .where(UserSummarizerConfig.userId == user_id, UserSummarizerConfig.task == task)
        .order_by(UserSummarizerConfig.ordinal)
    )
    return [_raw_dict(row) for row in result.scalars()]


async def get_candidate_raw(
    session: AsyncSession, user_id: str, task: str, candidate_id: str
) -> dict[str, Any] | None:
    """Read a saved raw candidate only within its owner and task scope."""
    row = await session.scalar(
        select(UserSummarizerConfig).where(
            UserSummarizerConfig.userId == user_id,
            UserSummarizerConfig.task == task,
            UserSummarizerConfig.id == candidate_id,
            UserSummarizerConfig.keySource == "raw",
        )
    )
    return _raw_dict(row) if row else None


async def _lock_chain_writes(session: AsyncSession) -> None:
    """Hold a database writer lock through commit, including empty chains.

    Row locks cannot fence missing rows or cross-task identity association. A
    table writer lock also serializes deletes from outside this repository while
    allowing PostgreSQL readers. SQLite's zero-row UPDATE starts its write
    transaction without changing data; its writer lock is database-wide.
    """
    if session.get_bind().dialect.name == "postgresql":
        await session.execute(text("LOCK TABLE user_summarizer_config IN SHARE ROW EXCLUSIVE MODE"))
    else:
        await session.execute(
            update(UserSummarizerConfig).where(false()).values(ordinal=UserSummarizerConfig.ordinal)
        )


async def upsert_chain(
    session: AsyncSession,
    user_id: str,
    task: str,
    candidates: list[dict[str, Any]],
    *,
    expected_version: str | None = None,
) -> list[dict[str, Any]]:
    """Replace a task's chain, validating all submitted identities before deletion.

    With ``expected_version``, the write raises ``StaleChainVersion`` unless the stored chain still
    has that version. A kept key does not follow a new provider or URL: ``EndpointKeyRequired``.

    ``apiKey`` per candidate: None means omitted, and only a matching owner/task raw identity
    keeps its stored secret; an empty string clears; a value is sealed into ``apiKeyCiphertext``
    (the plaintext column is never written). A value needs MEMORY_ENDPOINT_ENCRYPTION_KEY:
    without it ``EndpointCipherUnavailable`` is raised before anything is deleted, so no new
    plaintext key is ever stored. For a non-raw candidate the value is the endpoint key the
    gateway materialised from the key it holds; an omitted one stores no key, and the row stays
    until it is materialised. Missing IDs get new server UUIDs, never ordinal-based credential
    continuity.
    """
    supplied_ids = [cand["id"] for cand in candidates if cand.get("id") is not None]
    if len(set(supplied_ids)) != len(supplied_ids):
        raise InvalidCandidateIdentity("Invalid candidate identity")
    await _lock_chain_writes(session)
    owned_rows = (
        await session.execute(
            select(*UserSummarizerConfig.__table__.c)
            .where(UserSummarizerConfig.userId == user_id)
            .order_by(UserSummarizerConfig.ordinal)
        )
    ).all()
    # Before the identity check, so a stale write that names a removed row reads as stale.
    if expected_version is not None and expected_version != _chain_version(
        [row for row in owned_rows if row.task == task]
    ):
        raise StaleChainVersion("The summarizer chain changed")
    if not set(supplied_ids).issubset({row.id for row in owned_rows}):
        raise InvalidCandidateIdentity("Invalid candidate identity")
    prev = {row.id: row for row in owned_rows if row.task == task}

    now = clock.now_iso()
    revision = uuid4().hex
    cipher = endpoint_cipher()
    rows: list[UserSummarizerConfig] = []
    for ordinal, cand in enumerate(candidates):
        key_source = cand.get("keySource") or "raw"
        candidate_id = cand.get("id") if cand.get("id") is not None else str(uuid4())
        prior = prev.get(candidate_id)
        submitted = cand.get("apiKey")
        plaintext: str | None = None
        ciphertext: str | None = None
        if submitted:
            ciphertext = require_endpoint_cipher().encrypt(submitted)
        elif submitted is None and key_source == "raw" and prior and prior.keySource == "raw":
            if _has_key(prior) and (prior.provider, prior.baseUrl or "") != (
                cand["provider"],
                cand.get("baseUrl") or "",
            ):
                raise EndpointKeyRequired("apiKey is required when provider or baseUrl changes")
            ciphertext = prior.apiKeyCiphertext
            if prior.apiKey and not ciphertext and cipher is not None:
                ciphertext = cipher.encrypt(prior.apiKey)
            else:
                plaintext = prior.apiKey
        rows.append(
            UserSummarizerConfig(
                id=candidate_id,
                userId=user_id,
                task=task,
                ordinal=ordinal,
                provider=cand["provider"],
                baseUrl=cand.get("baseUrl"),
                apiKey=plaintext,
                apiKeyCiphertext=ciphertext,
                model=cand.get("model"),
                maxTokens=cand["maxTokens"],
                keySource=key_source,
                keyId=cand.get("keyId"),
                createdAt=prior.createdAt if prior else now,
                updatedAt=now,
                extra={
                    "revision": revision,
                    **({"ownerScoped": True} if cand.get("ownerScoped") else {}),
                },
            )
        )

    await session.execute(
        delete(UserSummarizerConfig).where(
            UserSummarizerConfig.userId == user_id, UserSummarizerConfig.task == task
        )
    )
    session.add_all(rows)
    await session.flush()
    return [_masked_dict(row) for row in rows]


async def delete_chain(session: AsyncSession, user_id: str, task: str) -> None:
    """Delete the whole candidate chain for a user's task (no-op if absent).
    Task-scoped — leaves the user's other task chains untouched."""
    await _lock_chain_writes(session)
    await session.execute(
        delete(UserSummarizerConfig).where(
            UserSummarizerConfig.userId == user_id, UserSummarizerConfig.task == task
        )
    )


async def _user_rows(session: AsyncSession, user_id: str) -> Sequence[UserSummarizerConfig]:
    result = await session.execute(
        select(UserSummarizerConfig)
        .where(UserSummarizerConfig.userId == user_id)
        .order_by(UserSummarizerConfig.task, UserSummarizerConfig.ordinal)
    )
    return result.scalars().all()


async def list_for_user(session: AsyncSession, user_id: str) -> list[dict[str, Any]]:
    """Return all of a user's candidates across tasks, masked, ordered by task
    then ordinal (so a caller can group into per-task chains)."""
    return [_masked_dict(row) for row in await _user_rows(session, user_id)]


async def list_chains_for_user(
    session: AsyncSession, user_id: str, tasks: Sequence[str]
) -> list[dict[str, Any]]:
    """One ``task``, ``version`` and masked ``candidates`` entry for each of *tasks*.

    One read gives all of them, so a version never stands for candidates that the caller did not
    get. A second read could pair a new version with old candidates, and a stale write would
    pass."""
    by_task: dict[str, list[UserSummarizerConfig]] = {}
    for row in await _user_rows(session, user_id):
        by_task.setdefault(row.task, []).append(row)
    return [
        {
            "task": task,
            "version": _chain_version(by_task.get(task, [])),
            "candidates": [_masked_dict(row) for row in by_task.get(task, [])],
        }
        for task in tasks
    ]

# Inject needs every stage that turns captured turns into synthesized memories to have a chain.
INJECT_REQUIRED_TASKS: tuple[str, ...] = ("digest", "facts", "adjudicator", "synthesis")


async def inject_ready(session: AsyncSession, user_id: str) -> bool:
    """Whether *user_id*'s model access is set up: a stored candidate for each of
    ``INJECT_REQUIRED_TASKS``, or a saved instance fallback open to them. From then on memory
    injects synthesized memories only. Stored rows only, never the env default, so a user who
    set up nothing keeps today's behaviour."""
    configured = set(
        await session.scalars(
            select(UserSummarizerConfig.task)
            .where(
                UserSummarizerConfig.userId == user_id,
                UserSummarizerConfig.task.in_(INJECT_REQUIRED_TASKS),
            )
            .distinct()
        )
    )
    return (
        configured.issuperset(INJECT_REQUIRED_TASKS)
        or await fallback_summarizer.serving_fallback(session, user_id) is not None
    )


async def has_chain(session: AsyncSession, user_id: str, task: str) -> bool:
    """Cheap existence check for a user's task chain — the inheritance predicate
    ("no stored rows", never "nothing buildable"). Same WHERE as get_chain/get_chain_raw,
    but a single id column and a LIMIT 1 so a caller on the hot path never loads or masks
    full candidate rows just to ask yes/no."""
    result = await session.execute(
        select(UserSummarizerConfig.id)
        .where(UserSummarizerConfig.userId == user_id, UserSummarizerConfig.task == task)
        .limit(1)
    )
    return result.first() is not None


async def seal_legacy_plaintext(session: AsyncSession) -> int:
    """Seal every legacy plaintext endpoint key and null the plaintext; returns rows changed.

    A no-op returning 0 while MEMORY_ENDPOINT_ENCRYPTION_KEY is unset. Idempotent and safe to
    run from several processes at once: each row is updated only while its plaintext is still the
    value that was read, so a concurrent edit or a second sealer leaves it untouched."""
    if (cipher := endpoint_cipher()) is None:
        return 0
    rows = (
        await session.execute(
            select(
                UserSummarizerConfig.userId,
                UserSummarizerConfig.task,
                UserSummarizerConfig.ordinal,
                UserSummarizerConfig.apiKey,
                UserSummarizerConfig.apiKeyCiphertext,
            ).where(UserSummarizerConfig.apiKey.is_not(None))
        )
    ).all()
    sealed = 0
    for row in rows:
        values: dict[str, Any] = {"apiKey": None}
        if row.apiKey and not row.apiKeyCiphertext:
            values["apiKeyCiphertext"] = cipher.encrypt(row.apiKey)
        result = await session.execute(
            update(UserSummarizerConfig)
            .where(
                UserSummarizerConfig.userId == row.userId,
                UserSummarizerConfig.task == row.task,
                UserSummarizerConfig.ordinal == row.ordinal,
                UserSummarizerConfig.apiKey == row.apiKey,
            )
            .values(**values)
        )
        sealed += cast(CursorResult[Any], result).rowcount or 0
    return sealed


def _unmaterialised() -> Any:
    return and_(
        UserSummarizerConfig.keySource != "raw",
        UserSummarizerConfig.apiKey.is_(None),
        UserSummarizerConfig.apiKeyCiphertext.is_(None),
    )


async def list_unmaterialised(session: AsyncSession) -> list[dict[str, Any]]:
    """Gateway-coupled rows (``inbound-key``/``provider-key``) that carry no endpoint key yet."""
    result = await session.execute(
        select(UserSummarizerConfig)
        .where(_unmaterialised())
        .order_by(UserSummarizerConfig.userId, UserSummarizerConfig.task, UserSummarizerConfig.ordinal)
    )
    return [_masked_dict(row) for row in result.scalars()]


async def materialise_row(
    session: AsyncSession,
    *,
    user_id: str,
    task: str,
    candidate_id: str,
    provider: str,
    base_url: str | None,
    api_key: str,
) -> bool:
    """Store the endpoint a gateway-coupled row stands for, only while it still has none.

    Compare-and-set on "no key yet", so two processes materialising the same row, or a save that
    raced the startup pass, never overwrite one another. Raises ``EndpointCipherUnavailable``
    without MEMORY_ENDPOINT_ENCRYPTION_KEY: the key is never stored in clear."""
    sealed = require_endpoint_cipher().encrypt(api_key)
    result = await session.execute(
        update(UserSummarizerConfig)
        .where(
            UserSummarizerConfig.userId == user_id,
            UserSummarizerConfig.task == task,
            UserSummarizerConfig.id == candidate_id,
            _unmaterialised(),
        )
        .values(provider=provider, baseUrl=base_url, apiKeyCiphertext=sealed)
    )
    return cast(CursorResult[Any], result).rowcount == 1


async def count_plaintext_rows(session: AsyncSession) -> int:
    """Rows still holding a legacy plaintext endpoint key."""
    return int(
        await session.scalar(
            select(func.count()).select_from(UserSummarizerConfig).where(UserSummarizerConfig.apiKey.is_not(None))
        )
        or 0
    )


async def count_unmaterialised_rows(session: AsyncSession) -> int:
    """Gateway-coupled rows with no endpoint key, which memory skips until they are materialised."""
    return int(
        await session.scalar(
            select(func.count()).select_from(UserSummarizerConfig).where(_unmaterialised())
        )
        or 0
    )
