"""A summarizer chain write can name the version that it replaces, and a stored endpoint key never
follows a changed endpoint.

The dispatcher tests go through ``memory_admin_call``. The race tests use a real file database, so
that each session has its own connection.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.sql import Select

from memtrunk_memory import api
from memtrunk_memory.admin.envelope import AdminCall
from memtrunk_memory.admin.summarizer import SUMMARIZER_TASKS, put_chain
from memtrunk_memory.admin.wire_summarizer import SummarizerConfigsResponse
from memtrunk_memory.api import MemoryActor, MemoryAdminError, memory_admin_call
from memtrunk_memory.repositories import summarizer_config as config_repo
from memtrunk_memory.shared.models import UserSummarizerConfig
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.test_user_summarizer_config_repo import _cand, _pause_identity_read

OWNER = "owner"
URL = "https://one.example/v1"
OTHER_URL = "https://two.example/v1"
STALE = "The summarizer chain changed since you read it: read the chain again, then save again"
NEEDS_KEY = "apiKey is required when provider or baseUrl changes"


async def _upsert(
    candidates: list[dict[str, Any]], *, expected_version: str | None = None, task: str = "digest"
) -> list[dict[str, Any]]:
    async with get_memory_sessionmaker()() as session, session.begin():
        return await config_repo.upsert_chain(
            session, OWNER, task, candidates, expected_version=expected_version
        )


async def _listed(task: str = "digest") -> dict[str, Any]:
    async with get_memory_sessionmaker()() as session:
        (entry,) = await config_repo.list_chains_for_user(session, OWNER, (task,))
    return entry


async def _version(task: str = "digest") -> str:
    return (await _listed(task))["version"]


async def _raw(task: str = "digest") -> list[dict[str, Any]]:
    async with get_memory_sessionmaker()() as session:
        return await config_repo.get_chain_raw(session, OWNER, task)


def _resend(chain: list[dict[str, Any]], **overrides: Any) -> list[dict[str, Any]]:
    """The candidates of *chain* as a client sends them back: each id, and no key."""
    return [_cand(id=c["id"], apiKey=None, **overrides) for c in chain]


async def _insert_row(**values: Any) -> None:
    """A row as a writer before the version stored it: no revision in ``extra``."""
    row = {
        "id": "old-row",
        "userId": OWNER,
        "task": "digest",
        "ordinal": 0,
        "provider": "anthropic",
        "baseUrl": URL,
        "apiKey": None,
        "model": "m",
        "maxTokens": 4096,
        "keySource": "raw",
        "createdAt": "2026-01-01T00:00:00.000Z",
        "updatedAt": "2026-01-01T00:00:00.000Z",
        "extra": {},
        **values,
    }
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(sa.insert(UserSummarizerConfig).values(**row))


# The version


async def test_a_write_with_the_current_version_works(db_engine):
    saved = await _upsert([_cand(model="old")])
    await _upsert(_resend(saved, model="new"), expected_version=await _version())
    assert [c["model"] for c in await _raw()] == ["new"]


async def test_the_list_gives_each_candidate_and_its_version_replaces_a_long_chain(db_engine):
    saved = await _upsert([_cand(model="one"), _cand(model="two")])
    listed = await _listed()
    assert [c["model"] for c in listed["candidates"]] == ["one", "two"]
    await _upsert(_resend(saved, model="new"), expected_version=listed["version"])
    assert [c["model"] for c in await _raw()] == ["new", "new"]


async def test_a_write_without_a_version_works_after_other_writes(db_engine):
    saved = await _upsert([_cand(model="one")])
    await _upsert(_resend(saved, model="two"))
    await _upsert(_resend(saved, model="three"))
    assert [c["model"] for c in await _raw()] == ["three"]


async def _edit_a_row(saved: list[dict[str, Any]]) -> None:
    await _upsert(_resend(saved, model="edited"))


async def _add_a_row(saved: list[dict[str, Any]]) -> None:
    await _upsert([*_resend(saved), _cand()])


async def _remove_a_row(saved: list[dict[str, Any]]) -> None:
    await _upsert(_resend(saved[:1]))


async def _reorder(saved: list[dict[str, Any]]) -> None:
    await _upsert(_resend(saved[::-1]))


@pytest.mark.parametrize("change", [_edit_a_row, _add_a_row, _remove_a_row, _reorder])
async def test_a_write_with_an_old_version_is_refused_and_changes_nothing(db_engine, change):
    """The stale write names each old row id, so a removed one must still read as stale."""
    saved = await _upsert([_cand(apiKey="k0"), _cand(apiKey="k1")])
    old_version = await _version()
    await change(saved)
    current = await _raw()
    with pytest.raises(config_repo.StaleChainVersion):
        await _upsert(_resend(saved, model="stale"), expected_version=old_version)
    assert await _raw() == current


async def test_a_stale_write_that_changes_a_url_with_no_key_reads_as_stale(db_engine):
    saved = await _upsert([_cand(baseUrl=URL)])
    old_version = await _version()
    await _upsert(_resend(saved, baseUrl=URL, model="edited"))
    with pytest.raises(config_repo.StaleChainVersion):
        await _upsert(_resend(saved, baseUrl=OTHER_URL), expected_version=old_version)


async def test_an_empty_chain_has_a_version_that_only_one_writer_can_fill(db_engine):
    empty = await _version()
    await _upsert([_cand(model="first")], expected_version=empty)
    with pytest.raises(config_repo.StaleChainVersion):
        await _upsert([_cand(model="second")], expected_version=empty)
    assert [c["model"] for c in await _raw()] == ["first"]


async def test_an_empty_version_is_a_stale_one_and_not_a_missing_one(db_engine):
    with pytest.raises(config_repo.StaleChainVersion):
        await _upsert([_cand()], expected_version="")


async def test_the_listed_version_works_when_the_id_order_is_not_the_chain_order(db_engine):
    await _insert_row(id="z-first", ordinal=0)
    await _insert_row(id="a-second", ordinal=1)
    await _upsert([], expected_version=await _version())
    assert await _raw() == []


async def test_each_task_has_its_own_version(db_engine):
    facts = await _version("facts")
    await _upsert([_cand()])
    await _upsert([_cand()], expected_version=facts, task="facts")
    assert len(await _raw("facts")) == 1


async def test_a_key_only_change_within_one_millisecond_changes_the_version(
    db_engine, monkeypatch
):
    monkeypatch.setattr(config_repo.clock, "now_iso", lambda: "2026-01-01T00:00:00.000Z")
    saved = await _upsert([_cand(apiKey="old-key")])
    before = await _listed()
    await _upsert([_cand(id=saved[0]["id"], apiKey="new-key")])
    after = await _listed()
    assert after["candidates"] == before["candidates"]
    assert after["version"] != before["version"]


@pytest.mark.parametrize("position", [0, 1])
async def test_materialising_any_row_changes_the_version(db_engine, position):
    await _upsert([_cand(keySource="inbound-key", keyId="k", apiKey=None) for _ in range(2)])
    before = await _listed()
    async with get_memory_sessionmaker()() as session, session.begin():
        assert await config_repo.materialise_row(
            session,
            user_id=OWNER,
            task="digest",
            candidate_id=before["candidates"][position]["id"],
            provider="anthropic",
            base_url=None,
            api_key="materialised",
        )
    after = await _listed()
    assert after["candidates"][position]["updatedAt"] == before["candidates"][position]["updatedAt"]
    assert after["version"] != before["version"]


async def test_a_row_with_no_revision_keeps_its_version_when_its_key_is_sealed(db_engine):
    """The version holds no key and no ciphertext, so sealing a legacy key does not change it."""
    await _insert_row(apiKey="legacy-plaintext")
    version = await _version()
    assert await _version() == version
    async with get_memory_sessionmaker()() as session, session.begin():
        assert await config_repo.seal_legacy_plaintext(session) == 1
    assert await _version() == version
    await _upsert(_resend([{"id": "old-row"}], baseUrl=URL), expected_version=version)
    assert [c["apiKey"] for c in await _raw()] == ["legacy-plaintext"]


# The key rule


@pytest.mark.parametrize(
    "change", [{"baseUrl": OTHER_URL}, {"baseUrl": None}, {"provider": "openai"}]
)
async def test_an_omitted_key_does_not_follow_a_changed_endpoint(db_engine, change):
    saved = await _upsert([_cand(baseUrl=URL, apiKey="k0"), _cand(baseUrl=URL, apiKey="k1")])
    current = await _raw()
    moved = [_cand(id=saved[1]["id"], **{"apiKey": None, "baseUrl": URL, **change})]
    with pytest.raises(config_repo.EndpointKeyRequired):
        await _upsert([*_resend(saved[:1], baseUrl=URL), *moved])
    assert await _raw() == current


async def test_a_legacy_plaintext_key_does_not_follow_a_changed_url(db_engine):
    await _insert_row(apiKey="legacy-plaintext")
    with pytest.raises(config_repo.EndpointKeyRequired):
        await _upsert(_resend([{"id": "old-row"}], baseUrl=OTHER_URL))
    assert [(c["baseUrl"], c["apiKey"]) for c in await _raw()] == [(URL, "legacy-plaintext")]


@pytest.mark.parametrize(("stored", "sent"), [(URL, URL), (None, ""), ("", None)])
async def test_an_omitted_key_is_kept_for_the_same_endpoint(db_engine, stored, sent):
    saved = await _upsert([_cand(baseUrl=stored, apiKey="kept")])
    await _upsert(_resend(saved, baseUrl=sent, model="edited"))
    assert [(c["model"], c["apiKey"]) for c in await _raw()] == [("edited", "kept")]


@pytest.mark.parametrize("key", ["new-key", ""])
async def test_a_changed_url_works_with_a_new_or_cleared_key(db_engine, key):
    saved = await _upsert([_cand(baseUrl=URL, apiKey="old-key")])
    await _upsert([_cand(id=saved[0]["id"], baseUrl=OTHER_URL, apiKey=key)])
    assert [(c["baseUrl"], c["apiKey"]) for c in await _raw()] == [(OTHER_URL, key or None)]


async def test_a_row_with_no_key_changes_its_endpoint_with_no_key(db_engine):
    saved = await _upsert([_cand(baseUrl=URL, apiKey=None)])
    await _upsert(_resend(saved, baseUrl=OTHER_URL, provider="openai"))
    assert [(c["baseUrl"], c["provider"], c["apiKey"]) for c in await _raw()] == [
        (OTHER_URL, "openai", None)
    ]


@pytest.mark.parametrize("key_source", ["inbound-key", "provider-key"])
async def test_a_row_that_stops_being_raw_keeps_no_key_so_its_url_can_change(
    db_engine, key_source
):
    saved = await _upsert([_cand(baseUrl=URL, apiKey="raw-key")])
    await _upsert(_resend(saved, baseUrl=OTHER_URL, keySource=key_source, keyId="k"))
    assert [c["apiKey"] for c in await _raw()] == [None]


# Through the dispatcher


def _actor() -> MemoryActor:
    return MemoryActor(
        user_id=OWNER,
        role="member",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )


async def _list_op() -> dict[str, Any]:
    result = await memory_admin_call("summarizer.list", _actor())
    SummarizerConfigsResponse.model_validate(result.body)
    return {entry["task"]: entry for entry in result.body["configs"]}


async def _put_op(candidates: list[dict[str, Any]], **body: Any) -> dict[str, Any]:
    body = {"task": "digest", "candidates": candidates, **body}
    return (await memory_admin_call("summarizer.put", _actor(), body=body)).body


async def test_the_operations_give_a_version_and_refuse_a_stale_write(db_engine):
    listed = await _list_op()
    assert list(listed) == list(SUMMARIZER_TASKS)
    empty = listed["digest"]["version"]
    saved = await _put_op([_cand(baseUrl=URL)], expectedVersion=empty)
    assert set(saved) == {"task", "candidates"}
    current = (await _list_op())["digest"]
    assert current["version"] != empty
    assert SummarizerConfigsResponse.model_validate(
        {"configs": [current], "fallbackAvailable": False, "fallbackModel": None}
    ).model_dump()["configs"][0]["version"] == current["version"]
    with pytest.raises(MemoryAdminError) as stale:
        await _put_op([], expectedVersion=empty)
    assert (stale.value.status_code, stale.value.detail) == (409, STALE)
    with pytest.raises(MemoryAdminError) as moved:
        await _put_op(_resend(saved["candidates"], baseUrl=OTHER_URL))
    assert (moved.value.status_code, moved.value.detail) == (422, NEEDS_KEY)
    assert (await _list_op())["digest"] == current
    await _put_op([], expectedVersion=current["version"])
    assert (await _list_op())["digest"]["candidates"] == []


def test_the_public_surface_exports_both_refusals():
    assert api.StaleChainVersion is config_repo.StaleChainVersion
    assert api.EndpointKeyRequired is config_repo.EndpointKeyRequired


async def test_a_direct_caller_of_the_operation_may_send_no_expected_version(db_engine):
    call = AdminCall({}, {}, {"task": "digest", "candidates": [_cand()]})
    result = await put_chain(_actor(), call)
    assert len(result.body["candidates"]) == 1


async def test_the_listed_version_stands_for_the_listed_candidates(db_file, monkeypatch):
    """A write lands just after the list read its rows. The version must be the old one too.

    The write adds a row. A second read in the same session keeps the loaded objects of the old
    keys, so only a new key shows it."""
    saved = await _upsert([_cand(model="old")])
    version = await _version()
    original = AsyncSession.execute
    fired = []

    async def interleaved(session, statement, *args, **kwargs):
        result = await original(session, statement, *args, **kwargs)
        if not fired and isinstance(statement, Select) and "user_summarizer_config" in str(statement):
            fired.append(statement)
            await _upsert([*_resend(saved, model="newer"), _cand()])
        return result

    monkeypatch.setattr(AsyncSession, "execute", interleaved)
    listed = (await _list_op())["digest"]
    assert fired
    assert [c["model"] for c in listed["candidates"]] == ["old"]
    assert listed["version"] == version
    with pytest.raises(MemoryAdminError) as stale:
        await _put_op([], expectedVersion=listed["version"])
    assert stale.value.status_code == 409


# Two writers


@pytest.fixture(params=["DELETE", "WAL"])
async def two_connections(tmp_path, request):
    """Sessions that wait for the writer lock, and sessions that fail at once when it is held."""
    url = f"sqlite+aiosqlite:///{tmp_path / 'chain_version.db'}"
    patient, impatient = create_async_engine(url), create_async_engine(url, connect_args={"timeout": 0})
    try:
        async with patient.begin() as connection:
            await connection.execute(sa.text(f"PRAGMA journal_mode={request.param}"))
            await connection.run_sync(UserSummarizerConfig.__table__.create)
        yield (
            async_sessionmaker(patient, expire_on_commit=False),
            async_sessionmaker(impatient, expire_on_commit=False),
        )
    finally:
        await patient.dispose()
        await impatient.dispose()


async def _write(session: AsyncSession, model: str, version: str) -> str:
    async with session.begin():
        await config_repo.upsert_chain(
            session, OWNER, "digest", [_cand(model=model)], expected_version=version
        )
    return model


async def _empty_version(sessions: async_sessionmaker[AsyncSession]) -> str:
    async with sessions() as session:
        (entry,) = await config_repo.list_chains_for_user(session, OWNER, ("digest",))
    return entry["version"]


async def _models(sessions: async_sessionmaker[AsyncSession]) -> list[str]:
    async with sessions() as session:
        return [c["model"] for c in await config_repo.get_chain(session, OWNER, "digest")]


async def test_of_two_parallel_writes_with_one_version_exactly_one_works(two_connections):
    sessions, _ = two_connections
    version = await _empty_version(sessions)
    async with sessions() as first, sessions() as second:
        outcomes = await asyncio.gather(
            _write(first, "first", version), _write(second, "second", version), return_exceptions=True
        )
    (winner,) = [o for o in outcomes if isinstance(o, str)]
    assert [type(o) for o in outcomes if o != winner] == [config_repo.StaleChainVersion]
    assert await _models(sessions) == [winner]


async def test_no_second_writer_passes_between_the_version_check_and_the_write(
    two_connections, monkeypatch
):
    sessions, impatient = two_connections
    version = await _empty_version(sessions)
    reached, resume = asyncio.Event(), asyncio.Event()
    succeeded = []
    async with sessions() as slow:
        await _pause_identity_read(slow, reached, resume, monkeypatch)
        first = asyncio.create_task(_write(slow, "first", version))
        try:
            await asyncio.wait_for(reached.wait(), timeout=5)
            try:
                async with impatient() as other:
                    succeeded.append(await _write(other, "second", version))
            except sa.exc.OperationalError as exc:
                assert "locked" in str(exc)
        finally:
            resume.set()
            succeeded.append(await asyncio.wait_for(first, timeout=5))
    assert succeeded == ["first"]
    async with sessions() as late:
        with pytest.raises(config_repo.StaleChainVersion):
            await _write(late, "second", version)
    assert await _models(sessions) == ["first"]
