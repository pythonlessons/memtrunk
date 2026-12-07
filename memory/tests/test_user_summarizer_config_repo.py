"""Tests for memtrunk_memory.repositories.summarizer_config (memory self-service,
ordered candidate chain with failover).

Round-trips run against the in-memory SQLite engine via the db_engine fixture.
Each repo op uses a FRESH session (mirrors the gateway's memory route) — get_chain* loads
ORM entities, so reading then upserting on the same session would collide on the
delete+reinsert; fresh sessions avoid the identity-map hazard.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.sql import Select

from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.models import UserSummarizerConfig
from memtrunk_memory.repositories import summarizer_config as config_repo


@pytest.fixture(autouse=True)
def _use_db(db_engine):  # noqa: ARG001 — fixture wires the in-memory engine + tables
    yield


def _cand(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "keySource": "raw",
        "provider": "anthropic",
        "baseUrl": None,
        "model": "claude-sonnet-4-6",
        "maxTokens": 4096,
        "keyId": None,
        "apiKey": "sk-secret",
    }
    base.update(overrides)
    return base


async def _upsert(
    user_id: str, task: str, candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    async with get_memory_sessionmaker()() as session:
        async with session.begin():
            return await config_repo.upsert_chain(session, user_id, task, candidates)


async def _get_chain(user_id: str, task: str) -> list[dict[str, Any]]:
    async with get_memory_sessionmaker()() as session:
        return await config_repo.get_chain(session, user_id, task)


async def _get_chain_raw(user_id: str, task: str) -> list[dict[str, Any]]:
    async with get_memory_sessionmaker()() as session:
        return await config_repo.get_chain_raw(session, user_id, task)


async def test_get_chain_missing_returns_empty():
    assert await _get_chain("no-such-user", "digest") == []


async def test_get_chain_raw_missing_returns_empty():
    assert await _get_chain_raw("no-such-user", "digest") == []


async def test_upsert_multi_candidate_then_get_chain_is_ordered_and_masked():
    masked = await _upsert(
        "user-1",
        "digest",
        [
            _cand(provider="anthropic", apiKey="sk-first"),
            _cand(provider="openai", baseUrl="https://api.openai.com/v1", apiKey="sk-second"),
        ],
    )
    assert [c["ordinal"] for c in masked] == [0, 1]

    chain = await _get_chain("user-1", "digest")
    assert [c["ordinal"] for c in chain] == [0, 1]
    assert chain[0]["provider"] == "anthropic"
    assert chain[1]["provider"] == "openai"
    assert all(c["apiKeyConfigured"] is True for c in chain)
    assert all("apiKey" not in c for c in chain)


async def test_get_chain_raw_returns_plaintext_in_ordinal_order():
    await _upsert(
        "user-2",
        "digest",
        [_cand(apiKey="sk-zero"), _cand(apiKey="sk-one")],
    )
    raw = await _get_chain_raw("user-2", "digest")
    assert [c["apiKey"] for c in raw] == ["sk-zero", "sk-one"]
    assert [c["ordinal"] for c in raw] == [0, 1]


async def test_masking_never_leaks_plaintext_in_get_chain():
    await _upsert("user-3", "digest", [_cand(apiKey="sk-super-secret-value")])
    chain = await _get_chain("user-3", "digest")
    assert "sk-super-secret-value" not in str(chain)


async def test_identity_preserves_distinct_secrets_through_reorder_edit_subset_and_reload(
    monkeypatch,
):
    monkeypatch.setattr(config_repo.clock, "now_iso", lambda: "2026-01-01T00:00:00.000Z")
    first = await _upsert("user-4", "digest", [_cand(apiKey="k0")])
    monkeypatch.setattr(config_repo.clock, "now_iso", lambda: "2026-02-01T00:00:00.000Z")
    masked = await _upsert(
        "user-4", "digest", [_cand(id=first[0]["id"], apiKey=None), _cand(apiKey="k1")]
    )
    monkeypatch.setattr(config_repo.clock, "now_iso", lambda: "2026-03-01T00:00:00.000Z")
    original = await _get_chain_raw("user-4", "digest")
    assert original[0]["createdAt"] != original[1]["createdAt"]
    assert masked[0]["id"] != masked[1]["id"]
    await _upsert(
        "user-4",
        "digest",
        [_cand(id=masked[1]["id"], apiKey=None), _cand(id=masked[0]["id"], apiKey=None)],
    )
    raw = await _get_chain_raw("user-4", "digest")
    assert [c["id"] for c in raw] == [masked[1]["id"], masked[0]["id"]]
    assert [c["apiKey"] for c in raw] == ["k1", "k0"]
    assert [c["createdAt"] for c in raw] == [original[1]["createdAt"], original[0]["createdAt"]]
    await _upsert("user-4", "digest", [_cand(id=masked[0]["id"], apiKey=None, model="edited")])
    kept = (await _get_chain_raw("user-4", "digest"))[0]
    assert (kept["id"], kept["ordinal"], kept["model"], kept["apiKey"]) == (
        masked[0]["id"],
        0,
        "edited",
        "k0",
    )
    assert kept["createdAt"] == original[0]["createdAt"]


async def test_no_id_never_inherits_prior_ordinal_secret():
    original = await _upsert("new-id", "digest", [_cand(apiKey="old-secret")])
    replacement = await _upsert("new-id", "digest", [_cand(apiKey=None)])
    assert replacement[0]["id"] != original[0]["id"]
    assert replacement[0]["apiKeyConfigured"] is False
    assert (await _get_chain_raw("new-id", "digest"))[0]["apiKey"] is None


@pytest.mark.parametrize("invalid_kind", ["unknown", "foreign", "stale", "duplicate"])
async def test_invalid_identity_rejected_before_any_chain_deletion(invalid_kind):
    own = await _upsert("owner", "digest", [_cand(apiKey="own-secret")])
    foreign = await _upsert("other", "digest", [_cand(apiKey="foreign-secret")])
    stale = await _upsert("owner", "facts", [_cand()])
    await _upsert("owner", "facts", [])
    invalid_id = {
        "unknown": "unknown-id",
        "foreign": foreign[0]["id"],
        "stale": stale[0]["id"],
        "duplicate": own[0]["id"],
    }[invalid_kind]
    async with get_memory_sessionmaker()() as session:
        async with session.begin():
            with pytest.raises(
                config_repo.InvalidCandidateIdentity, match="Invalid candidate identity"
            ):
                await config_repo.upsert_chain(
                    session,
                    "owner",
                    "digest",
                    [
                        _cand(id=own[0]["id"], apiKey=None),
                        _cand(id=invalid_id, apiKey=None),
                    ],
                )
    assert (await _get_chain_raw("owner", "digest"))[0]["apiKey"] == "own-secret"
    assert await _get_chain("owner", "digest") == own
    assert await _get_chain("other", "digest") == foreign


async def test_same_owner_id_can_associate_other_task_without_inheriting_secret():
    digest = await _upsert("task-owner", "digest", [_cand(apiKey="digest-secret")])
    facts = await _upsert("task-owner", "facts", [_cand(id=digest[0]["id"], apiKey=None)])
    assert facts[0]["id"] == digest[0]["id"]
    assert facts[0]["apiKeyConfigured"] is False
    assert (await _get_chain_raw("task-owner", "digest"))[0]["apiKey"] == "digest-secret"
    await _upsert("task-owner", "facts", [_cand(id=digest[0]["id"], apiKey="facts-secret")])
    await _upsert("task-owner", "facts", [_cand(id=digest[0]["id"], apiKey=None)])
    assert (await _get_chain_raw("task-owner", "facts"))[0]["apiKey"] == "facts-secret"


async def test_write_only_secret_empty_string_clears():
    saved = await _upsert("user-5", "digest", [_cand(apiKey="k0")])
    await _upsert("user-5", "digest", [_cand(id=saved[0]["id"], apiKey="")])
    raw = await _get_chain_raw("user-5", "digest")
    assert raw[0]["apiKey"] is None
    chain = await _get_chain("user-5", "digest")
    assert chain[0]["apiKeyConfigured"] is False


async def test_known_id_key_replacement_and_nonraw_transitions_drop_the_raw_key():
    saved = await _upsert("transitions", "digest", [_cand(apiKey="old-secret")])
    candidate_id = saved[0]["id"]
    await _upsert("transitions", "digest", [_cand(id=candidate_id, apiKey="new-secret")])
    assert (await _get_chain_raw("transitions", "digest"))[0]["apiKey"] == "new-secret"
    for key_source in ("provider-key", "inbound-key"):
        await _upsert(
            "transitions",
            "digest",
            [
                _cand(
                    id=candidate_id,
                    keySource=key_source,
                    keyId="key-id",
                    apiKey=None,
                ),
            ],
        )
        assert (await _get_chain_raw("transitions", "digest"))[0]["apiKey"] is None
        await _upsert("transitions", "digest", [_cand(id=candidate_id, apiKey=None)])
        assert (await _get_chain_raw("transitions", "digest"))[0]["apiKey"] is None
        await _upsert("transitions", "digest", [_cand(id=candidate_id, apiKey="new-secret")])


async def test_upsert_replaces_whole_chain():
    await _upsert("user-6", "digest", [_cand(), _cand(), _cand()])
    assert len(await _get_chain("user-6", "digest")) == 3
    await _upsert("user-6", "digest", [_cand()])
    assert len(await _get_chain("user-6", "digest")) == 1


async def test_a_non_raw_candidate_stores_the_endpoint_key_it_is_given_and_none_otherwise():
    """The key on a gateway-coupled row is the endpoint the gateway materialised (the route drops
    anything pasted on such a row); with none supplied the row keeps no key and inherits none."""
    await _upsert(
        "user-7",
        "digest",
        [
            _cand(keySource="provider-key", keyId="key-abc", apiKey="sk-materialised"),
            _cand(keySource="inbound-key", keyId="key-def", apiKey=None),
        ],
    )
    raw = await _get_chain_raw("user-7", "digest")
    assert (raw[0]["keySource"], raw[0]["keyId"], raw[0]["apiKey"]) == (
        "provider-key",
        "key-abc",
        "sk-materialised",
    )
    assert (raw[1]["keySource"], raw[1]["keyId"], raw[1]["apiKey"]) == ("inbound-key", "key-def", None)


async def test_delete_chain_removes_all_candidates():
    await _upsert("user-8", "digest", [_cand(), _cand()])
    async with get_memory_sessionmaker()() as session:
        async with session.begin():
            await config_repo.delete_chain(session, "user-8", "digest")
    assert await _get_chain("user-8", "digest") == []


async def test_delete_chain_is_task_scoped():
    await _upsert("user-9", "digest", [_cand(apiKey="sk-digest")])
    await _upsert("user-9", "facts", [_cand(apiKey="sk-facts")])
    async with get_memory_sessionmaker()() as session:
        async with session.begin():
            await config_repo.delete_chain(session, "user-9", "digest")
    assert await _get_chain("user-9", "digest") == []
    facts = await _get_chain("user-9", "facts")
    assert len(facts) == 1 and facts[0]["apiKeyConfigured"] is True


async def test_delete_missing_chain_is_noop():
    async with get_memory_sessionmaker()() as session:
        async with session.begin():
            await config_repo.delete_chain(session, "absent", "digest")  # must not raise


async def test_list_for_user_grouped_ordered_by_task_then_ordinal():
    await _upsert("user-10", "procedures", [_cand()])
    await _upsert("user-10", "digest", [_cand(provider="anthropic"), _cand(provider="openai")])
    async with get_memory_sessionmaker()() as session:
        rows = await config_repo.list_for_user(session, "user-10")
    assert [(r["task"], r["ordinal"]) for r in rows] == [
        ("digest", 0),
        ("digest", 1),
        ("procedures", 0),
    ]
    assert all("apiKey" not in r for r in rows)


async def test_upsert_stores_key_source_and_key_id_per_candidate():
    await _upsert(
        "user-11",
        "digest",
        [
            _cand(keySource="raw", apiKey="sk-raw"),
            _cand(keySource="inbound-key", keyId="pk-1", apiKey=None),
        ],
    )
    chain = await _get_chain("user-11", "digest")
    assert chain[0]["keySource"] == "raw" and chain[0]["apiKeyConfigured"] is True
    assert chain[1]["keySource"] == "inbound-key" and chain[1]["keyId"] == "pk-1"
    assert chain[1]["apiKeyConfigured"] is False


@pytest.fixture(params=["DELETE", "WAL"])
async def file_database(tmp_path, request):
    path = tmp_path / "candidate_race.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    sync_engine = sa.create_engine(f"sqlite:///{path}", connect_args={"timeout": 0})
    try:
        async with engine.begin() as connection:
            await connection.execute(sa.text(f"PRAGMA journal_mode={request.param}"))
            await connection.run_sync(UserSummarizerConfig.__table__.create)
        yield async_sessionmaker(engine, expire_on_commit=False), sync_engine
    finally:
        await engine.dispose()
        sync_engine.dispose()


async def _file_upsert(sessions, user_id, task, candidates):
    async with sessions() as session, session.begin():
        return await config_repo.upsert_chain(session, user_id, task, candidates)


async def _file_raw(sessions, user_id, task):
    async with sessions() as session:
        return await config_repo.get_chain_raw(session, user_id, task)


def _try_concurrent_write(engine, statement):
    try:
        with engine.begin() as connection:
            connection.execute(statement)
    except sa.exc.OperationalError as exc:
        assert "locked" in str(exc)
        return False
    return True


async def _pause_identity_read(session, reached, resume, monkeypatch):
    original_execute = session.execute

    async def paused_execute(statement, *args, **kwargs):
        result = await original_execute(statement, *args, **kwargs)
        if isinstance(statement, Select):
            reached.set()
            await resume.wait()
        return result

    monkeypatch.setattr(session, "execute", paused_execute)


@pytest.mark.parametrize("concurrent_change", ["delete", "empty-chain", "explicit-clear"])
async def test_delayed_save_cannot_resurrect_concurrently_deleted_or_cleared_key(
    file_database, monkeypatch, concurrent_change
):
    sessions, sync_engine = file_database
    saved = await _file_upsert(sessions, "owner", "digest", [_cand(apiKey="must-not-resurrect")])
    await _file_upsert(sessions, "owner", "facts", [_cand(apiKey="other-task-secret")])
    await _file_upsert(sessions, "other", "digest", [_cand(apiKey="other-owner-secret")])
    other_task = await _file_raw(sessions, "owner", "facts")
    other_owner = await _file_raw(sessions, "other", "digest")
    reached, resume = asyncio.Event(), asyncio.Event()
    table = UserSummarizerConfig.__table__
    scoped = (table.c.userId == "owner") & (table.c.task == "digest")
    statement = (
        table.update().where(scoped).values(apiKey=None)
        if concurrent_change == "explicit-clear"
        else table.delete().where(scoped)
    )
    async with sessions() as delayed_session:
        await _pause_identity_read(delayed_session, reached, resume, monkeypatch)

        async def delayed_save():
            async with delayed_session.begin():
                return await config_repo.upsert_chain(
                    delayed_session,
                    "owner",
                    "digest",
                    [
                        _cand(id=saved[0]["id"], apiKey=None, model="delayed-edit"),
                    ],
                )

        delayed = asyncio.create_task(delayed_save())
        try:
            await asyncio.wait_for(reached.wait(), timeout=5)
            committed_while_read_paused = await asyncio.to_thread(
                _try_concurrent_write, sync_engine, statement
            )
        finally:
            resume.set()
            await asyncio.wait_for(delayed, timeout=5)
        if not committed_while_read_paused:
            if concurrent_change == "empty-chain":
                await _file_upsert(sessions, "owner", "digest", [])
            elif concurrent_change == "delete":
                async with sessions() as session, session.begin():
                    await config_repo.delete_chain(session, "owner", "digest")
            else:
                await _file_upsert(
                    sessions, "owner", "digest", [_cand(id=saved[0]["id"], apiKey="")]
                )
    final = await _file_raw(sessions, "owner", "digest")
    if concurrent_change == "explicit-clear":
        assert len(final) == 1
        assert final[0]["id"] == saved[0]["id"]
        assert final[0]["apiKey"] is None
    else:
        assert final == []
    assert committed_while_read_paused is False
    assert await _file_raw(sessions, "owner", "facts") == other_task
    assert await _file_raw(sessions, "other", "digest") == other_owner


@pytest.mark.parametrize("operation", ["empty-upsert", "missing-delete"])
async def test_missing_chain_is_locked_until_commit_and_later_new_candidate_survives(
    file_database, monkeypatch, operation
):
    sessions, sync_engine = file_database
    reached, resume = asyncio.Event(), asyncio.Event()
    statement = UserSummarizerConfig.__table__.insert().values(
        id="concurrent-server-id",
        userId="owner",
        task="digest",
        ordinal=0,
        provider="anthropic",
        apiKey="new-candidate-secret",
        model="new-model",
        maxTokens=4096,
        keySource="raw",
        keyId=None,
        createdAt="2026-01-01T00:00:00.000Z",
        extra={},
    )
    async with sessions() as clearing_session:
        if operation == "empty-upsert":
            await _pause_identity_read(clearing_session, reached, resume, monkeypatch)

        async def clear_missing_chain():
            async with clearing_session.begin():
                if operation == "empty-upsert":
                    await config_repo.upsert_chain(clearing_session, "owner", "digest", [])
                else:
                    await config_repo.delete_chain(clearing_session, "owner", "digest")
                    reached.set()
                    await resume.wait()

        clearing = asyncio.create_task(clear_missing_chain())
        try:
            await asyncio.wait_for(reached.wait(), timeout=5)
            committed_while_clear_paused = await asyncio.to_thread(
                _try_concurrent_write, sync_engine, statement
            )
        finally:
            resume.set()
            await asyncio.wait_for(clearing, timeout=5)
        if not committed_while_clear_paused:
            assert await asyncio.to_thread(_try_concurrent_write, sync_engine, statement)
    final = await _file_raw(sessions, "owner", "digest")
    assert len(final) == 1
    assert final[0]["id"] == "concurrent-server-id"
    assert final[0]["apiKey"] == "new-candidate-secret"
    assert committed_while_clear_paused is False


@pytest.mark.parametrize("change", ["delete", "empty-chain", "explicit-clear"])
async def test_waiting_save_reads_latest_identity_only_after_concurrent_change_commits(
    file_database, monkeypatch, change
):
    sessions, _ = file_database
    saved = await _file_upsert(sessions, "owner", "digest", [_cand(apiKey="old-secret")])
    attempted, identity_read = asyncio.Event(), asyncio.Event()
    async with sessions() as changing_session, sessions() as saving_session:
        await changing_session.begin()
        if change == "delete":
            await config_repo.delete_chain(changing_session, "owner", "digest")
        elif change == "empty-chain":
            await config_repo.upsert_chain(changing_session, "owner", "digest", [])
        else:
            await config_repo.upsert_chain(
                changing_session,
                "owner",
                "digest",
                [
                    _cand(id=saved[0]["id"], apiKey=""),
                ],
            )
        original_execute = saving_session.execute

        async def observe_waiting_save(statement, *args, **kwargs):
            attempted.set()
            if isinstance(statement, Select):
                identity_read.set()
            return await original_execute(statement, *args, **kwargs)

        monkeypatch.setattr(saving_session, "execute", observe_waiting_save)

        async def waiting_save():
            async with saving_session.begin():
                return await config_repo.upsert_chain(
                    saving_session,
                    "owner",
                    "digest",
                    [
                        _cand(id=saved[0]["id"], apiKey=None, model="edited-after-wait"),
                    ],
                )

        saving = asyncio.create_task(waiting_save())
        try:
            await asyncio.wait_for(attempted.wait(), timeout=5)
            assert not identity_read.is_set()
            assert not saving.done()
            await changing_session.commit()
            if change == "explicit-clear":
                updated = await asyncio.wait_for(saving, timeout=5)
                assert updated[0]["id"] == saved[0]["id"]
                assert updated[0]["apiKeyConfigured"] is False
            else:
                with pytest.raises(config_repo.InvalidCandidateIdentity):
                    await asyncio.wait_for(saving, timeout=5)
        finally:
            await changing_session.rollback()
            await asyncio.gather(saving, return_exceptions=True)
    final = await _file_raw(sessions, "owner", "digest")
    if change == "explicit-clear":
        assert final[0]["apiKey"] is None
        assert final[0]["model"] == "edited-after-wait"
    else:
        assert final == []


async def test_writer_lock_survives_flush_until_transaction_commit(file_database, monkeypatch):
    sessions, sync_engine = file_database
    reached, resume = asyncio.Event(), asyncio.Event()
    async with sessions() as saving_session:
        original_flush = saving_session.flush

        async def pause_after_flush(*args, **kwargs):
            result = await original_flush(*args, **kwargs)
            reached.set()
            await resume.wait()
            return result

        monkeypatch.setattr(saving_session, "flush", pause_after_flush)

        async def save():
            async with saving_session.begin():
                await config_repo.upsert_chain(saving_session, "owner", "digest", [_cand()])

        saving = asyncio.create_task(save())
        delete_all = UserSummarizerConfig.__table__.delete()
        try:
            await asyncio.wait_for(reached.wait(), timeout=5)
            assert not await asyncio.to_thread(_try_concurrent_write, sync_engine, delete_all)
        finally:
            resume.set()
            await asyncio.wait_for(saving, timeout=5)
        assert await asyncio.to_thread(_try_concurrent_write, sync_engine, delete_all)
    assert await _file_raw(sessions, "owner", "digest") == []


@pytest.mark.parametrize("operation", ["upsert", "delete"])
async def test_postgresql_writer_lock_precedes_identity_reads_and_any_deletion(operation):
    session = MagicMock(spec=AsyncSession)
    session.get_bind.return_value.dialect = postgresql.dialect()
    session.execute = AsyncMock(return_value=MagicMock(all=lambda: []))
    session.flush = AsyncMock()
    if operation == "upsert":
        await config_repo.upsert_chain(session, "owner", "digest", [])
    else:
        await config_repo.delete_chain(session, "owner", "digest")
    statements = [
        str(call.args[0].compile(dialect=postgresql.dialect()))
        for call in session.execute.call_args_list
    ]
    assert statements[0] == "LOCK TABLE user_summarizer_config IN SHARE ROW EXCLUSIVE MODE"
    assert statements[-1].startswith("DELETE FROM user_summarizer_config")
    if operation == "upsert":
        assert statements[1].startswith("SELECT ")
        assert 'user_summarizer_config."apiKey"' in statements[1]


async def test_sqlite_writer_lock_is_zero_row_update_before_identity_read():
    session = MagicMock(spec=AsyncSession)
    session.get_bind.return_value.dialect = sqlite.dialect()
    session.execute = AsyncMock(return_value=MagicMock(all=lambda: []))
    session.flush = AsyncMock()
    await config_repo.upsert_chain(session, "owner", "digest", [])
    statements = [
        str(call.args[0].compile(dialect=sqlite.dialect()))
        for call in session.execute.call_args_list
    ]
    assert (
        statements[0]
        == "UPDATE user_summarizer_config SET ordinal=user_summarizer_config.ordinal WHERE 0 = 1"
    )
    assert statements[1].startswith("SELECT ")
