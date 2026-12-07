"""A copy of a shared provider key needs an enabled master admin at every use; a copy of the user's
own key (marked by the gateway after it checked ownership) needs only an enabled principal. The
inject filter keeps raw conversation turns out of what memory injects."""

from __future__ import annotations

import types
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import update

from memtrunk_memory.injection import recall_injection as inj
from memtrunk_memory.injection.injection import synthesized_only
from memtrunk_memory.ingestion.summarizer_resolution import resolve_summarizer_key_source
from memtrunk_memory.repositories import summarizer_config
from memtrunk_memory.repositories.summarizer_config import INJECT_REQUIRED_TASKS, inject_ready
from memtrunk_memory.shared.models import MemoryPrincipal
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.settings_support import enable_auth, reset_settings_caches


@pytest.fixture
async def member(db_engine, monkeypatch):
    enable_auth(monkeypatch)
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add(
            MemoryPrincipal(
                userId="member", role="member", enabled=True, syncedAt="2026-10-15T00:00:00.000Z"
            )
        )


def _cfg(**over):
    return {
        "keySource": "provider-key",
        "provider": "anthropic",
        "baseUrl": None,
        "apiKey": "TEST-MATERIALISED",
        "ownerScoped": False,
        **over,
    }


async def _resolve(cfg):
    async with get_memory_sessionmaker()() as session:
        return await resolve_summarizer_key_source(session, "member", cfg)


async def test_a_members_copy_of_a_shared_key_is_refused(member):
    assert await _resolve(_cfg()) is None


async def test_a_members_copy_of_their_own_key_resolves(member):
    resolved = await _resolve(_cfg(ownerScoped=True))
    assert resolved is not None and resolved[2] == "TEST-MATERIALISED" and resolved[3] is False


async def test_a_disabled_principal_cannot_use_even_their_own_key(member):
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(
            update(MemoryPrincipal).where(MemoryPrincipal.userId == "member").values(enabled=False)
        )
    assert await _resolve(_cfg(ownerScoped=True)) is None


async def test_the_owner_scoped_marker_round_trips_through_the_chain(member):
    row = {
        "keySource": "provider-key",
        "provider": "anthropic",
        "model": "m",
        "maxTokens": 256,
        "keyId": "k",
        "apiKey": None,
        "ownerScoped": True,
    }
    async with get_memory_sessionmaker()() as session, session.begin():
        await summarizer_config.upsert_chain(session, "member", "digest", [row])
    async with get_memory_sessionmaker()() as session:
        (raw,) = await summarizer_config.get_chain_raw(session, "member", "digest")
        (masked,) = await summarizer_config.get_chain(session, "member", "digest")
    assert raw["ownerScoped"] is True
    assert "ownerScoped" not in masked


def test_synthesized_only_drops_raw_turns_and_keeps_everything_else():
    rows = [
        {"id": 1, "tier": "working", "role": "user"},
        {"id": 2, "tier": "episodic", "role": "assistant"},
        {"id": 3, "tier": "episodic", "role": "summary"},
        {"id": 4, "tier": "semantic", "role": "fact"},
        {"id": 5, "tier": "semantic", "role": "procedure"},
        {"id": 6, "tier": "knowledge", "role": "doc"},
        {"id": 7, "tier": "agent_reported", "role": "agent_report"},
    ]
    assert [r["id"] for r in synthesized_only(rows)] == [3, 4, 5, 6, 7]
    assert synthesized_only([]) == []


_ROW = {"sessionId": "s1", "ts": "2026-07-10T09:00:00.000Z", "score": 0.9}
_RAW = {**_ROW, "id": 1, "role": "user", "tier": "working", "content": "raw turn text"}
_FACT = {**_ROW, "id": 2, "role": "fact", "tier": "semantic", "content": "synthesized fact text"}
_CANDIDATE = {"keySource": "raw", "provider": "anthropic", "model": "m", "maxTokens": 256, "apiKey": ""}


async def _configure(user_id, tasks):
    async with get_memory_sessionmaker()() as session, session.begin():
        for task in tasks:
            await summarizer_config.upsert_chain(session, user_id, task, [_CANDIDATE])


@pytest.mark.parametrize(
    ("tasks", "ready"),
    [
        ((), False),
        (INJECT_REQUIRED_TASKS[:-1], False),
        (("digest", "facts", "procedures", "usefulness"), False),
        (INJECT_REQUIRED_TASKS, True),
    ],
)
async def test_inject_is_ready_only_when_all_four_stages_have_a_candidate(db_engine, tasks, ready):
    await _configure("u1", tasks)
    await _configure("u2", INJECT_REQUIRED_TASKS)
    async with get_memory_sessionmaker()() as session:
        assert await inject_ready(session, "u1") is ready


async def _injected_block(user_id):
    patches = (
        patch.object(inj, "memory_injection_enabled", return_value=True),
        patch.object(inj, "_memory_opt_in", return_value=True),
        patch.object(inj, "recall", AsyncMock(return_value=[dict(_RAW), dict(_FACT)])),
    )
    for p in patches:
        p.start()
    try:
        reset_settings_caches()
        request = types.SimpleNamespace(state=types.SimpleNamespace())
        result = await inj._build_recalled_memory(
            request, lambda: "How?", user_id, None, attribution_session_id="attr-1"
        )
    finally:
        for p in patches:
            p.stop()
    return result.block


async def test_raw_turns_are_injected_until_model_access_is_set_up_and_never_after(db_engine):
    before = await _injected_block("u1")
    await _configure("u1", INJECT_REQUIRED_TASKS)
    after = await _injected_block("u1")

    assert "raw turn text" in before and "synthesized fact text" in before
    assert "raw turn text" not in after and "synthesized fact text" in after
