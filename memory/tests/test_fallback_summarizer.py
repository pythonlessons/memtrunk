"""The instance fallback summarizer: one sealed endpoint a master admin sets at runtime, served only
to users the mirrored principal allows and only while their spend today is under its cap."""

from __future__ import annotations

import ast
import importlib.util
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

import memtrunk_memory
from memtrunk_memory.admin import summarizer as summarizer_admin
from memtrunk_memory.api import MemoryActor, MemoryAdminError, memory_admin_call
from memtrunk_memory.ingestion.llm_endpoint_status import NO_ENDPOINT_WARNING, llm_endpoint_status
from memtrunk_memory.ingestion.summarizer import (
    ApiSummarizer,
    ExtractiveSummarizer,
    reset_summarizer_for_testing,
)
from memtrunk_memory.ingestion.summarizer_resolution import (
    adjudication_available_for,
    llm_summarizer_available_for,
    resolve_summarizer_for_user,
)
from memtrunk_memory.repositories import digest_spend, fallback_summarizer, summarizer_config
from memtrunk_memory.repositories.fallback_summarizer import serving_fallback
from memtrunk_memory.repositories.summarizer_config import INJECT_REQUIRED_TASKS, inject_ready
from memtrunk_memory.shared.data_migration import COPIED_TABLES, _copy_columns
from memtrunk_memory.shared.models import (
    MemoryBase,
    MemoryFallbackSummarizer,
    MemoryPrincipal,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.settings_support import enable_auth, reset_settings_caches

SECRET = "FALLBACK-SECRET-KEY-0123456789"
SEED_SECRET = "ENV-SEED-SECRET-KEY-0123456789"
_OMIT = object()


def _actor(**over: Any) -> MemoryActor:
    fields: dict[str, Any] = {
        "user_id": "admin-1",
        "role": "master_admin",
        "auth_enabled": True,
        "can_read_all": True,
        "is_master_admin": True,
        "read_only": False,
        "impersonating": False,
    }
    return MemoryActor(**{**fields, **over})


_AUDITOR = {"user_id": "auditor-1", "role": "auditor", "is_master_admin": False, "read_only": True}
_MEMBER = {"user_id": "u-member", "role": "member", "can_read_all": False, "is_master_admin": False}


async def _put(actor: MemoryActor | None = None, **over: Any) -> Any:
    body: dict[str, Any] = {
        "provider": "anthropic",
        "model": "fallback-model",
        "baseUrl": None,
        "apiKey": SECRET,
        "enabled": True,
        "dailyCapUsd": 1.0,
        **over,
    }
    body = {k: v for k, v in body.items() if v is not _OMIT}
    return await memory_admin_call("fallback_summarizer.put", actor or _actor(), body=body)


async def _get(actor: MemoryActor | None = None) -> dict[str, Any]:
    return (await memory_admin_call("fallback_summarizer.get", actor or _actor())).body


async def _principal(
    user_id: str, *, allowed: bool, enabled: bool = True, role: str = "member"
) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add(
            MemoryPrincipal(
                userId=user_id,
                role=role,
                enabled=enabled,
                summarizerFallbackAllowed=allowed,
                syncedAt="2026-10-30T00:00:00.000Z",
            )
        )


async def _chain(user_id: str, task: str = "digest", **kw: Any) -> list[Any]:
    return await resolve_summarizer_for_user(get_memory_sessionmaker(), user_id, task, **kw)


def _llms(chain: list[Any]) -> list[ApiSummarizer]:
    return [c for c in chain if isinstance(c, ApiSummarizer)]


async def _spend(user_id: str, cost_usd: float) -> None:
    await digest_spend.add_daily_cost(
        get_memory_sessionmaker(),
        user_id=user_id,
        bucket_day=datetime.now(UTC).strftime("%Y-%m-%d"),
        cost_usd=cost_usd,
    )


@pytest.fixture(autouse=True)
def _fresh_instance_summarizer():
    reset_summarizer_for_testing()
    yield
    reset_summarizer_for_testing()


@pytest.fixture
def auth(db_engine, monkeypatch):
    enable_auth(monkeypatch)


@pytest.fixture
def env_seed(monkeypatch):
    """Request this before ``auth``: it clears the settings cache, which would drop ``auth``'s pin."""
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", SEED_SECRET)
    reset_settings_caches()
    reset_summarizer_for_testing()


# --- the resolver gate ------------------------------------------------------------------


async def test_fallback_appended_only_for_allowed_principal(auth):
    await _put()
    await _principal("allowed", allowed=True)
    await _principal("denied", allowed=False)
    await _principal("off", allowed=True, enabled=False)

    (served,) = _llms(await _chain("allowed"))
    assert served._model == "fallback-model"
    for user_id in ("denied", "off", "unknown"):
        chain = await _chain(user_id)
        assert _llms(chain) == [] and any(isinstance(c, ExtractiveSummarizer) for c in chain)


async def test_the_gate_is_open_while_auth_is_disabled(db_engine):
    await _put()
    assert len(_llms(await _chain("anyone"))) == 1


async def test_fallback_skipped_at_daily_cap(auth):
    await _put(dailyCapUsd=0.5)
    await _principal("u1", allowed=True)
    assert len(_llms(await _chain("u1"))) == 1
    await _spend("u1", 0.49)
    assert len(_llms(await _chain("u1"))) == 1
    await _spend("u1", 0.01)
    assert _llms(await _chain("u1")) == []


async def test_zero_cap_disables_fallback(auth):
    await _put(dailyCapUsd=0)
    await _principal("u1", allowed=True)
    assert _llms(await _chain("u1")) == []
    assert not await llm_summarizer_available_for(get_memory_sessionmaker(), "u1")


async def test_a_users_own_candidates_come_first_and_stay_for_users_without_access(auth):
    await _put()
    await _principal("u1", allowed=True)
    await _principal("u2", allowed=False)
    own = {
        "keySource": "raw",
        "provider": "anthropic",
        "model": "own-model",
        "maxTokens": 256,
        "apiKey": "OWN-KEY",
    }
    own["baseUrl"] = "https://api.anthropic.com"
    for user_id in ("u1", "u2"):
        async with get_memory_sessionmaker()() as session, session.begin():
            await summarizer_config.upsert_chain(session, user_id, "digest", [own])
    assert [c._model for c in _llms(await _chain("u1"))] == ["own-model", "fallback-model"]
    assert [c._model for c in _llms(await _chain("u2"))] == ["own-model"]


async def test_db_row_overrides_env_seed(env_seed, auth):
    await _principal("u1", allowed=True)
    seed_only = _llms(await _chain("u1"))
    assert len(seed_only) == 1 and seed_only[0]._api_key is None and seed_only[0]._model is None

    await _put(model="row-model")
    (served,) = _llms(await _chain("u1"))
    assert served._model == "row-model" and served._api_key == SECRET

    await _put(enabled=False)
    chain = await _chain("u1")
    assert _llms(chain) == [] and any(isinstance(c, ExtractiveSummarizer) for c in chain)


async def test_env_seed_gated_per_user(env_seed, auth):
    await _principal("allowed", allowed=True)
    await _principal("denied", allowed=False)
    assert len(_llms(await _chain("allowed"))) == 1
    chain = await _chain("denied")
    assert _llms(chain) == [] and any(isinstance(c, ExtractiveSummarizer) for c in chain)


async def test_env_seed_is_capped_like_a_row(env_seed, auth):
    await _principal("u1", allowed=True)
    await _spend("u1", 1.0)
    assert _llms(await _chain("u1")) == []


async def test_provider_key_fallback_rechecks_master_admin_owner(auth):
    await _principal("admin-1", allowed=False, role="master_admin")
    await _principal("u1", allowed=True)
    await _put(keySource="provider-key", keyId="pk-1")
    assert len(_llms(await _chain("u1"))) == 1

    for change in ({"role": "admin"}, {"enabled": False}):
        async with get_memory_sessionmaker()() as session, session.begin():
            await session.execute(
                update(MemoryPrincipal).where(MemoryPrincipal.userId == "admin-1").values(**change)
            )
        assert _llms(await _chain("u1")) == []
        async with get_memory_sessionmaker()() as session, session.begin():
            await session.execute(
                update(MemoryPrincipal)
                .where(MemoryPrincipal.userId == "admin-1")
                .values(role="master_admin", enabled=True)
            )
    assert len(_llms(await _chain("u1"))) == 1


async def test_a_deleted_owner_stops_a_provider_key_fallback(auth):
    await _principal("admin-1", allowed=False, role="master_admin")
    await _principal("u1", allowed=True)
    await _put(keySource="provider-key", keyId="pk-1")
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.delete(await session.get(MemoryPrincipal, "admin-1"))
    assert _llms(await _chain("u1")) == []


async def test_saved_change_applies_next_resolution(auth):
    await _principal("u1", allowed=True)
    assert _llms(await _chain("u1")) == []
    await _put(model="first")
    assert [c._model for c in _llms(await _chain("u1"))] == ["first"]
    await _put(model="second")
    assert [c._model for c in _llms(await _chain("u1"))] == ["second"]
    await _put(enabled=False)
    assert _llms(await _chain("u1")) == []


async def test_availability_counts_fallback_only_when_allowed(auth):
    await _put(dailyCapUsd=0.5)
    await _principal("allowed", allowed=True)
    await _principal("denied", allowed=False)
    sm = get_memory_sessionmaker()
    assert await llm_summarizer_available_for(sm, "allowed")
    assert await adjudication_available_for(sm, "allowed")
    assert not await llm_summarizer_available_for(sm, "denied")
    assert not await adjudication_available_for(sm, "denied")
    await _spend("allowed", 5.0)
    assert await llm_summarizer_available_for(sm, "allowed"), (
        "a spent cap throttles, it does not unconfigure"
    )
    assert _llms(await _chain("allowed")) == []


async def _boom(*_a: Any, **_kw: Any) -> Any:
    raise RuntimeError("db down")


async def test_a_failed_entitlement_lookup_closes_toward_the_non_llm_default(
    env_seed, auth, monkeypatch
):
    await _principal("u1", allowed=True)
    assert len(_llms(await _chain("u1"))) == 1

    monkeypatch.setattr("memtrunk_memory.repositories.fallback_summarizer.user_entitled", _boom)
    chain = await _chain("u1")
    assert _llms(chain) == [] and any(isinstance(c, ExtractiveSummarizer) for c in chain)


async def test_a_failed_spend_lookup_withholds_the_fallback(auth, monkeypatch):
    await _put()
    await _principal("u1", allowed=True)
    monkeypatch.setattr(digest_spend, "get_daily_cost", _boom)
    chain = await _chain("u1")
    assert _llms(chain) == [] and any(isinstance(c, ExtractiveSummarizer) for c in chain)
    assert await llm_summarizer_available_for(get_memory_sessionmaker(), "u1"), (
        "readiness ignores the cap"
    )


async def test_inject_readiness_counts_the_fallback_only_for_allowed_users(auth):
    await _principal("allowed", allowed=True)
    await _principal("denied", allowed=False)
    sm = get_memory_sessionmaker()
    async with sm() as session:
        assert not await inject_ready(session, "allowed")
    await _put()
    async with sm() as session:
        assert await inject_ready(session, "allowed")
        assert not await inject_ready(session, "denied")
    await _put(enabled=False)
    async with sm() as session:
        assert not await inject_ready(session, "allowed")
    assert len(INJECT_REQUIRED_TASKS) == 4


async def _serving(user_id: str) -> bool:
    async with get_memory_sessionmaker()() as session:
        return await serving_fallback(session, user_id) is not None


async def _all_readiness(user_id: str) -> tuple[bool, bool, bool]:
    return await _serving(user_id), (await _advertised(user_id))[0], await _ready(user_id)


async def _advertised(user_id: str) -> tuple[bool, str | None]:
    body = (
        await memory_admin_call("summarizer.list", _actor(**{**_MEMBER, "user_id": user_id}))
    ).body
    return body["fallbackAvailable"], body["fallbackModel"]


async def _ready(user_id: str) -> bool:
    async with get_memory_sessionmaker()() as session:
        return await inject_ready(session, user_id)


@pytest.mark.parametrize(
    ("saved", "allowed", "serves"),
    [
        (None, True, False),
        ({}, True, True),
        ({}, False, False),
        ({"enabled": False}, True, False),
        ({"dailyCapUsd": 0}, True, False),
        ({"apiKey": None}, True, False),
    ],
    ids=["no-row", "serving", "not-entitled", "disabled", "cap-zero", "keyless"],
)
async def test_availability_and_inject_readiness_are_one_predicate(auth, saved, allowed, serves):
    if saved is not None:
        await _put(**saved)
    await _principal("u1", allowed=allowed)
    assert await _advertised("u1") == ((True, "fallback-model") if serves else (False, None))
    assert await _ready("u1") is serves


@pytest.mark.parametrize("change", [{"role": "admin"}, {"enabled": False}, "deleted"])
async def test_a_demoted_disabled_or_deleted_owner_ends_availability_and_readiness(auth, change):
    await _principal("admin-1", allowed=False, role="master_admin")
    await _principal("u1", allowed=True)
    await _put(keySource="provider-key", keyId="pk-1")
    assert await _all_readiness("u1") == (True, True, True)

    async with get_memory_sessionmaker()() as session, session.begin():
        if change == "deleted":
            await session.delete(await session.get(MemoryPrincipal, "admin-1"))
        else:
            await session.execute(
                update(MemoryPrincipal).where(MemoryPrincipal.userId == "admin-1").values(**change)
            )
    assert await _all_readiness("u1") == (False, False, False)


async def test_a_saved_fallback_serves_anyone_while_auth_is_disabled(db_engine):
    await _put(keySource="provider-key", keyId="pk-1")
    assert await _all_readiness("nobody-mirrored") == (True, True, True)


async def test_a_spent_cap_throttles_without_changing_availability_or_readiness(auth):
    await _put(dailyCapUsd=0.5)
    await _principal("u1", allowed=True)
    await _spend("u1", 5.0)
    assert _llms(await _chain("u1")) == []
    assert await _advertised("u1") == (True, "fallback-model")
    assert await _ready("u1") is True


async def test_an_env_seed_serves_the_resolver_but_is_not_advertised_or_ready(env_seed, auth):
    await _principal("u1", allowed=True)
    assert len(_llms(await _chain("u1"))) == 1
    assert await _advertised("u1") == (False, None)
    assert await _ready("u1") is False


async def test_status_counts_a_serving_saved_fallback_as_a_configured_endpoint(auth):
    sm = get_memory_sessionmaker()
    assert not (await llm_endpoint_status(sm)).configured
    await _put()
    status = await llm_endpoint_status(sm)
    assert status.configured and NO_ENDPOINT_WARNING not in status.warnings
    await _put(enabled=False)
    status = await llm_endpoint_status(sm)
    assert not status.configured and NO_ENDPOINT_WARNING in status.warnings
    await _put(dailyCapUsd=0)
    assert not (await llm_endpoint_status(sm)).configured


# --- the admin operations ----------------------------------------------------------------


async def test_put_requires_master_admin_and_refuses_impersonation(db_engine):
    for overrides in (_MEMBER, _AUDITOR, {"read_only": True}, {"impersonating": True}):
        with pytest.raises(MemoryAdminError) as raised:
            await _put(_actor(**overrides))
        assert raised.value.status_code == 403
    assert (await _get())["configured"] is False
    assert (await _put()).body["configured"] is True


async def test_get_is_for_admins_and_auditors_only(db_engine):
    with pytest.raises(MemoryAdminError) as raised:
        await _get(_actor(**_MEMBER))
    assert raised.value.status_code == 403
    await _get(_actor(**_AUDITOR, can_read_all=True))


async def test_auditor_get_has_no_key_material(db_engine):
    await _put(keySource="provider-key", keyId="pk-1")
    body = await _get(_actor(**_AUDITOR, can_read_all=True))
    assert body["apiKeyConfigured"] is True
    assert set(body) == {
        "configured",
        "provider",
        "baseUrl",
        "model",
        "keySource",
        "keyId",
        "apiKeyConfigured",
        "enabled",
        "dailyCapUsd",
        "updatedAt",
        "updatedBy",
    }
    assert SECRET not in json.dumps(body)


async def test_an_unconfigured_fallback_reads_closed(db_engine):
    assert await _get() == {
        "configured": False,
        "provider": None,
        "baseUrl": None,
        "model": None,
        "keySource": None,
        "keyId": None,
        "apiKeyConfigured": False,
        "enabled": False,
        "dailyCapUsd": 1.0,
        "updatedAt": None,
        "updatedBy": None,
    }


async def _stored_key() -> str | None:
    async with get_memory_sessionmaker()() as session:
        row = await session.get(MemoryFallbackSummarizer, 1, populate_existing=True)
        return row.apiKeyCiphertext if row else None


async def test_key_write_only_semantics(db_engine):
    await _put()
    sealed = await _stored_key()
    assert sealed and SECRET not in sealed

    omitted = (await _put(apiKey=_OMIT, model="renamed")).body
    assert omitted["apiKeyConfigured"] is True and omitted["model"] == "renamed"
    assert await _stored_key() == sealed

    assert (await _put(apiKey=None)).body["apiKeyConfigured"] is False
    assert await _stored_key() is None

    await _put()
    assert (await _put(apiKey="")).body["apiKeyConfigured"] is False

    await _put(apiKey="SECOND-KEY")
    assert await _stored_key() not in (None, sealed)


async def test_a_kept_key_never_follows_a_change_of_source(db_engine):
    await _put()
    sealed = await _stored_key()
    with pytest.raises(MemoryAdminError) as raised:
        await _put(apiKey=_OMIT, keySource="provider-key", keyId="pk-1")
    assert raised.value.status_code == 422 and "keySource" in raised.value.detail
    assert await _stored_key() == sealed
    assert (await _get())["keySource"] == "raw"

    await _put(keySource="provider-key", keyId="pk-1")
    sealed = await _stored_key()
    with pytest.raises(MemoryAdminError) as raised:
        await _put(apiKey=_OMIT, keySource="raw")
    assert raised.value.status_code == 422
    assert await _stored_key() == sealed
    assert (await _get())["keySource"] == "provider-key"

    await _put(keySource="raw")
    assert await _stored_key() is not None
    async with get_memory_sessionmaker()() as session, session.begin():
        after = await fallback_summarizer.put_fallback(
            session,
            provider="anthropic",
            base_url=None,
            model="fallback-model",
            key_source="provider-key",
            key_id="pk-1",
            enabled=True,
            daily_cap_usd=1.0,
            updated_by="admin-1",
            api_key=None,
            replace_key=False,
        )
    assert after["keySource"] == "provider-key" and after["apiKeyConfigured"] is False
    assert await _stored_key() is None


async def test_changing_the_endpoint_without_a_key_is_refused_and_keeps_the_stored_key(db_engine):
    await _put(baseUrl="https://one.example.test")
    sealed = await _stored_key()
    for change in (
        {"baseUrl": "https://two.example.test"},
        {"baseUrl": None},
        {"provider": "openai"},
    ):
        with pytest.raises(MemoryAdminError) as raised:
            await _put(apiKey=_OMIT, **change)
        assert raised.value.status_code == 422 and "apiKey is required" in raised.value.detail
        assert await _stored_key() == sealed
    body = await _get()
    assert (body["provider"], body["baseUrl"]) == ("anthropic", "https://one.example.test")


async def test_changing_the_endpoint_with_a_key_replaces_the_key(db_engine):
    await _put(baseUrl="https://one.example.test")
    sealed = await _stored_key()
    body = (await _put(baseUrl="https://two.example.test", apiKey="NEW-KEY")).body
    assert body["baseUrl"] == "https://two.example.test" and body["apiKeyConfigured"] is True
    assert await _stored_key() not in (None, sealed)


async def test_an_unchanged_endpoint_without_a_key_keeps_the_stored_key(db_engine):
    await _put(baseUrl="https://one.example.test")
    sealed = await _stored_key()
    await _put(apiKey=_OMIT, baseUrl="https://one.example.test", enabled=False)
    assert await _stored_key() == sealed


async def test_a_provider_key_records_the_sealing_admin_as_owner(db_engine):
    await _put(keySource="provider-key", keyId="pk-1")
    async with get_memory_sessionmaker()() as session:
        row = await session.get(MemoryFallbackSummarizer, 1, populate_existing=True)
        assert (row.ownerUserId, row.updatedBy) == ("admin-1", "admin-1")
    await _put(_actor(user_id="admin-2"), apiKey=_OMIT, keySource="provider-key", keyId="pk-1")
    async with get_memory_sessionmaker()() as session:
        row = await session.get(MemoryFallbackSummarizer, 1, populate_existing=True)
        assert (row.ownerUserId, row.updatedBy) == ("admin-1", "admin-2")
    await _put(keySource="raw")
    async with get_memory_sessionmaker()() as session:
        assert (
            await session.get(MemoryFallbackSummarizer, 1, populate_existing=True)
        ).ownerUserId is None


async def test_put_refuses_without_encryption_key(db_engine, monkeypatch):
    monkeypatch.delenv("MEMORY_ENDPOINT_ENCRYPTION_KEY")
    reset_settings_caches()
    with pytest.raises(MemoryAdminError) as raised:
        await _put()
    assert (
        raised.value.status_code == 409
        and raised.value.detail == summarizer_admin.STORAGE_UNAVAILABLE
    )
    async with get_memory_sessionmaker()() as session:
        assert await session.scalar(select(MemoryFallbackSummarizer.id)) is None
    assert (await _put(apiKey=_OMIT)).body["apiKeyConfigured"] is False


async def test_a_key_sealed_under_another_secret_reads_as_no_key(auth, monkeypatch):
    await _put()
    await _principal("u1", allowed=True)
    monkeypatch.setenv("MEMORY_ENDPOINT_ENCRYPTION_KEY", Fernet.generate_key().decode())
    reset_settings_caches()
    assert _llms(await _chain("u1")) == []


async def test_the_audit_row_carries_the_masked_view_and_never_a_key(db_engine):
    first = await _put()
    second = await _put(model="other", apiKey="SECOND-KEY-VALUE")
    (event,) = second.audit
    assert (event.action, event.target_type) == ("memory.fallbackSummarizer", "setting")
    assert event.before == first.body and event.after == second.body
    dumped = json.dumps([asdict(e) for r in (first, second) for e in r.audit])
    assert SECRET not in dumped and "SECOND-KEY-VALUE" not in dumped


@pytest.mark.parametrize(
    "bad",
    [
        {"provider": "nonesuch"},
        {"baseUrl": "ftp://example.test"},
        {"model": ""},
        {"dailyCapUsd": -1},
        {"keySource": "inbound-key"},
        {"ownerUserId": "admin-1"},
    ],
)
async def test_a_bad_body_is_a_422_and_writes_nothing(db_engine, bad):
    with pytest.raises(MemoryAdminError) as raised:
        await _put(**bad)
    assert raised.value.status_code == 422
    assert (await _get())["configured"] is False


# --- what a user may learn ---------------------------------------------------------------


async def test_the_summarizer_list_exposes_only_availability_and_model(auth):
    await _put()
    await _principal("allowed", allowed=True)
    await _principal("denied", allowed=False)
    allowed = (
        await memory_admin_call("summarizer.list", _actor(**{**_MEMBER, "user_id": "allowed"}))
    ).body
    denied = (
        await memory_admin_call("summarizer.list", _actor(**{**_MEMBER, "user_id": "denied"}))
    ).body
    assert (allowed["fallbackAvailable"], allowed["fallbackModel"]) == (True, "fallback-model")
    assert (denied["fallbackAvailable"], denied["fallbackModel"]) == (False, None)
    assert set(allowed) == {"configs", "fallbackAvailable", "fallbackModel"}
    assert SECRET not in json.dumps(allowed) and "FALLBACK-SECRET" not in json.dumps(denied)


async def test_the_overview_carries_no_fallback_fields_and_leaks_no_key(auth):
    await _put()
    await _principal("allowed", allowed=True)
    body = (
        await memory_admin_call(
            "reads.overview",
            _actor(**{**_MEMBER, "user_id": "allowed"}),
            body={"deepEnabledProjects": [], "deepDisabledProjects": []},
        )
    ).body
    assert body["summarizerLlmConfigured"] is True
    assert not {"fallbackAvailable", "fallbackModel"} & set(body)
    assert SECRET not in json.dumps(body)


# --- storage ----------------------------------------------------------------------------

_MIGRATION = (
    Path(memtrunk_memory.__file__).parent
    / "migrations"
    / "versions"
    / "0003_instance_fallback.py"
)


def _migration(dialect: str = "postgresql") -> tuple[Any, SimpleNamespace]:
    recorded = SimpleNamespace(tables={}, columns=[], dropped=[])
    fake_op = SimpleNamespace(
        get_bind=lambda: SimpleNamespace(dialect=SimpleNamespace(name=dialect)),
        create_table=lambda name, *items, **_kw: recorded.tables.update(
            {name: {i.name for i in items if hasattr(i, "type")}}
        ),
        add_column=lambda table, column: recorded.columns.append((table, column.name)),
        drop_column=lambda table, name: recorded.dropped.append(("column", table, name)),
        drop_table=lambda name: recorded.dropped.append(("table", name)),
    )
    spec = importlib.util.spec_from_file_location("fallback_revision_under_test", _MIGRATION)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.op = fake_op
    return module, recorded


def test_the_migration_creates_exactly_the_models_table_and_the_closed_column():
    module, recorded = _migration()
    module.upgrade()
    model = MemoryBase.metadata.tables["memory_fallback_summarizer"]
    assert recorded.tables == {"memory_fallback_summarizer": {c.name for c in model.columns}}
    assert recorded.columns == [("memory_principal", "summarizerFallbackAllowed")]
    column = MemoryBase.metadata.tables["memory_principal"].c.summarizerFallbackAllowed
    assert column.nullable is False and str(column.server_default.arg) == "0"


def test_the_migration_follows_0002_and_undoes_itself():
    module, recorded = _migration()
    assert (module.revision, module.down_revision) == (
        "0003_instance_fallback",
        "0002_memory_service_api_key",
    )
    module.downgrade()
    assert recorded.dropped == [
        ("column", "memory_principal", "summarizerFallbackAllowed"),
        ("table", "memory_fallback_summarizer"),
    ]


def test_the_data_copy_never_reads_the_target_only_column_or_table():
    principal = MemoryBase.metadata.tables["memory_principal"]
    assert "summarizerFallbackAllowed" in principal.c
    assert "summarizerFallbackAllowed" not in _copy_columns(principal)
    assert set(_copy_columns(principal)) == {c.name for c in principal.c} - {
        "summarizerFallbackAllowed",
        "memoryGrants",
        "memorySelf",
    }
    assert "memory_fallback_summarizer" not in {t.name for t in COPIED_TABLES}


def test_the_migration_refuses_a_non_postgres_dialect():
    module, _ = _migration("sqlite")
    with pytest.raises(RuntimeError, match="PostgreSQL-only"):
        module.upgrade()


async def test_the_fallback_table_holds_one_row_only(db_engine):
    await _put()
    async with get_memory_sessionmaker()() as session:
        session.add(
            MemoryFallbackSummarizer(
                id=2, provider="anthropic", model="m", enabled=True, dailyCapUsd=1.0, updatedAt="t"
            )
        )
        with pytest.raises(IntegrityError):
            await session.commit()


def test_every_revision_id_fits_the_alembic_version_column():
    ids = [
        ast.literal_eval(node.value)
        for path in _MIGRATION.parent.glob("*.py")
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "revision" for t in node.targets)
    ]
    assert len(ids) >= 3
    assert [i for i in ids if len(i) > 32] == []
