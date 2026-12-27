"""Enrichment sends no stored text of a user whose memory is off.

The selections leave the rows of such a user out. A send scope reads the switch again before each
embedder request. The embeddings go through the real router over ``httpx.MockTransport``, so each
request passes the send gate.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import select, update

from memtrunk_memory.ingestion import backlog_cursor, enrichment, job_send_scope
from memtrunk_memory.repositories import principals, session_memory, stats
from memtrunk_memory.shared.models import (
    VECTOR_DIM,
    MemoryCaptureTurn,
    MemoryPrincipal,
    MemoryPrincipalOrg,
    SessionMemory,
    SessionMemoryChunk,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import OrgSnapshot
from tests.capture_support import insert_capture_turns
from tests.send_gate_support import MODEL, Embedders
from tests.settings_support import reset_settings_caches

_TS = "2026-08-18T00:00:00.000Z"
_PROJECT = "/p"
_OFF_STATES: dict[str, dict[str, Any]] = {
    "self_off": {"memorySelfEnabled": False},
    "admin_off": {"memoryAdminEnabled": False},
    "user_disabled": {"enabled": False},
    "org_off": {"orgId": "closed"},
    "org_inactive": {"orgId": "idle"},
    "org_missing": {"orgId": "unmirrored"},
}
_DEEP_FORBID = {"memoryGrants": {"deep": {"state": "off"}}}
_SELECTIONS = ("live", "backlog", "embedding", "chunk")


@pytest.fixture(autouse=True)
def _signed_in(db_engine: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("MEMORY_MIN_CONTENT_CHARS", "0")
    monkeypatch.setenv("MEMORY_CHUNK_MIN_CONTENT_CHARS", "5")
    monkeypatch.setattr(enrichment, "effective_live_share_pct", lambda: 0)
    reset_settings_caches()


@pytest_asyncio.fixture
async def embedders(monkeypatch: pytest.MonkeyPatch) -> Embedders:
    found = Embedders(monkeypatch)
    monkeypatch.setattr(enrichment, "get_embedder", lambda: found.router)
    return found


async def _person(user_id: str, **fields: Any) -> None:
    values: dict[str, Any] = {
        "userId": user_id,
        "enabled": True,
        "memoryEnabled": True,
        "memoryAdminEnabled": True,
        "memorySelfEnabled": True,
        "syncedAt": _TS,
    }
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add(MemoryPrincipal(**values | fields))


async def _closed_orgs() -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add_all(
            [
                MemoryPrincipalOrg(orgId="closed", memoryEnabled=False, active=True, syncedAt=_TS),
                MemoryPrincipalOrg(orgId="idle", memoryEnabled=True, active=False, syncedAt=_TS),
            ]
        )


async def _switch(user_id: str, *, on: bool) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(
            update(MemoryPrincipal)
            .where(MemoryPrincipal.userId == user_id)
            .values(memorySelfEnabled=on)
        )


def _text(user_id: str, number: int) -> str:
    return f"stored turn {number} of {user_id}"


async def _turns(*users: str) -> None:
    """One captured turn for each name, oldest first."""
    async with get_memory_sessionmaker()() as session, session.begin():
        await insert_capture_turns(
            session,
            [
                {
                    "ts": f"2026-08-18T00:00:{number:02d}.000Z",
                    "userId": user_id,
                    "sessionId": "s1",
                    "project": _PROJECT,
                    "role": "user",
                    "content": _text(user_id, number),
                }
                for number, user_id in enumerate(users)
            ],
        )


async def _memories(*users: str, embedded: bool = False) -> None:
    """One memory row for each name, lowest id first. *embedded* rows carry a current vector."""
    vector = [1.0, *([0.0] * (VECTOR_DIM - 1))]
    async with get_memory_sessionmaker()() as session, session.begin():
        await session_memory.insert_memories(
            session,
            [
                {
                    "userId": user_id,
                    "sessionId": "s1",
                    "project": _PROJECT,
                    "ts": _TS,
                    "role": "user",
                    "content": _text(user_id, number),
                    "enrichedAt": _TS,
                    "embedding": vector if embedded else None,
                    "embeddingModel": MODEL if embedded else None,
                }
                for number, user_id in enumerate(users)
            ],
        )


async def _select(selection: str, *users: str, limit: int = 10) -> list[str]:
    """Seed one row for each name and return the texts that *selection* picks."""
    sm = get_memory_sessionmaker()
    if selection in ("live", "backlog"):
        await _turns(*users)
    else:
        await _memories(*users, embedded=selection == "chunk")
    if selection == "live":
        rows = await session_memory.get_unenriched_for_sessions(sm, session_ids=["s1"], limit=limit)
    elif selection == "backlog":
        rows = await session_memory.get_unenriched(sm, limit=limit)
    elif selection == "embedding":
        rows = await session_memory.fetch_embedding_stale(sm, embedding_model=MODEL, limit=limit)
    else:
        rows = await session_memory.fetch_chunk_stale(
            sm, embedding_model=MODEL, min_content_chars=5, limit=limit
        )
    return sorted(row["content"] for row in rows)


@pytest.mark.parametrize("selection", _SELECTIONS)
async def test_a_selection_leaves_out_the_rows_of_an_off_user(selection: str):
    await _person("on")
    await _person("off", memorySelfEnabled=False)

    picked = await _select(selection, "off", "on", "nobody")

    # "nobody" has no mirror row, so it is never off.
    assert picked == [_text("on", 1), _text("nobody", 2)]


@pytest.mark.parametrize("state", _OFF_STATES)
async def test_each_off_state_leaves_the_turns_out(state: str):
    await _closed_orgs()
    await _person("on")
    await _person("off", **_OFF_STATES[state])

    assert await _select("backlog", "off", "on") == [_text("on", 1)]


@pytest.mark.parametrize("selection", _SELECTIONS)
async def test_a_small_batch_fills_with_the_rows_of_other_users(selection: str):
    await _person("on")
    await _person("off", memorySelfEnabled=False)
    users = ["off", "off", "off", "on", "on"]
    if selection == "embedding":  # The newest rows come first.
        users.reverse()

    picked = await _select(selection, *users, limit=2)

    assert [text.rsplit(" ", 1)[1] for text in picked] == ["on", "on"]


@pytest.mark.parametrize("selection", _SELECTIONS)
async def test_a_deep_memory_forbid_alone_keeps_the_rows_selected(selection: str):
    await _person("forbidden", **_DEEP_FORBID)
    async with get_memory_sessionmaker()() as session:
        assert await principals.hard_off_user_ids(session, ["forbidden"]) == {"forbidden"}

    assert await _select(selection, "forbidden") == [_text("forbidden", 0)]


async def test_the_awaiting_count_leaves_out_an_off_user():
    await _person("off", memorySelfEnabled=False)
    await _turns("off", "on")

    assert await stats.enrichment_backlog(get_memory_sessionmaker()) == 1


@pytest.mark.parametrize("auth", ["true", "false"])
async def test_the_project_count_of_an_off_user_is_empty(auth: str, monkeypatch):
    await _person("on")
    await _person("off", memorySelfEnabled=False)
    await _turns("off", "on")
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()
    sm = get_memory_sessionmaker()

    counts = [await stats.awaiting_embedding_by_project(sm, user_id=u) for u in ("off", "on")]

    assert counts == [{} if auth == "true" else {_PROJECT: 1}, {_PROJECT: 1}]


@pytest.mark.parametrize(("auth", "waiting"), [("true", 1), ("false", 2)])
async def test_the_vector_backlog_leaves_out_an_off_user(auth: str, waiting: int, monkeypatch):
    await _person("off", memorySelfEnabled=False)
    await _memories("off", "on")
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()

    backlog = await stats.embed_backlog(get_memory_sessionmaker())

    assert backlog["nullEmbedding"] == waiting


async def _failed(user_id: str, *, attempts: int) -> None:
    """Give the rows of *user_id* that many failed embeddings and a backoff window after _TS."""
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(
            update(SessionMemory)
            .where(SessionMemory.userId == user_id)
            .values(embedAttempts=attempts, embedNextAttemptAt="2026-08-18T01:00:00.000Z")
        )


@pytest.mark.parametrize(("auth", "withheld"), [("true", 1), ("false", 2)])
async def test_the_quarantine_count_leaves_out_an_off_user(auth: str, withheld: int, monkeypatch):
    await _person("off", memorySelfEnabled=False)
    await _memories("off", "on")
    await _failed("off", attempts=1)
    await _failed("on", attempts=1)
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()

    backlog = await stats.embed_backlog(get_memory_sessionmaker(), now=_TS)

    assert backlog["quarantined"] == withheld


@pytest.mark.parametrize(("auth", "highest"), [("true", 2), ("false", 7)])
async def test_the_attempts_maximum_leaves_out_an_off_user(auth: str, highest: int, monkeypatch):
    await _person("off", memorySelfEnabled=False)
    await _memories("off", "on")
    await _failed("off", attempts=7)
    await _failed("on", attempts=2)
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()

    backlog = await stats.embed_backlog(get_memory_sessionmaker())

    assert backlog["maxAttempts"] == highest


async def _stored() -> list[tuple[str, str | None, int, str | None]]:
    """(userId, embeddingModel, embedAttempts, embedLastError) of each memory row, by id."""
    async with get_memory_sessionmaker()() as session:
        rows = await session.scalars(select(SessionMemory).order_by(SessionMemory.id))
        return [(r.userId, r.embeddingModel, r.embedAttempts, r.embedLastError) for r in rows]


def _sent(embedders: Embedders) -> list[list[str]]:
    return [texts for _url, texts in embedders.requests]


def _switch_off_after(
    monkeypatch: pytest.MonkeyPatch, module: Any, name: str, user_id: str = "off"
) -> None:
    """Turn the memory of *user_id* off after the selection *name* of *module* returned."""
    real: Callable[..., Awaitable[Any]] = getattr(module, name)

    async def select_then_switch(*args: Any, **kwargs: Any) -> Any:
        rows = await real(*args, **kwargs)
        await _switch(user_id, on=False)
        return rows

    monkeypatch.setattr(module, name, select_then_switch)


def _no_embed_failure_was_recorded() -> bool:
    return enrichment._batch_last_failure_kind is None


async def test_a_switch_off_after_the_selection_stops_the_batch(embedders, monkeypatch):
    await _person("on")
    await _person("off")
    await _turns("on", "off")  # The off user is not the first row.
    sm = get_memory_sessionmaker()
    with monkeypatch.context() as scoped:
        _switch_off_after(scoped, enrichment, "_select_batch_rows")

        enriched = await enrichment.enrich_batch(sm)

    # One off owner refuses the whole batched request.
    assert (enriched, _sent(embedders), await _stored()) == (0, [], [])
    assert _no_embed_failure_was_recorded()
    # The next selection leaves the off user out, so the other row goes.
    assert await enrichment.enrich_batch(sm) == 1
    assert _sent(embedders) == [[_text("on", 0)]]


@pytest.mark.parametrize("switched", [True, False])
async def test_a_switch_off_during_a_request_stops_the_failover(embedders, switched: bool):
    await _person("off")
    await _turns("off")

    async def fail(_texts: list[str]) -> int:
        if switched:
            await _switch("off", on=False)
        return 503

    embedders.on_request = fail

    enriched = await enrichment.enrich_batch(get_memory_sessionmaker())

    # With memory on, the router tries the second endpoint and the row is stored with no vector.
    expected = (1, 0, []) if switched else (2, 1, [("off", None, 0, None)])
    assert (len(embedders.requests), enriched, await _stored()) == expected
    assert _no_embed_failure_was_recorded() is switched


async def test_a_failed_state_read_sends_nothing(embedders, monkeypatch):
    await _person("on")
    await _turns("on")

    async def fail(*_args: Any) -> set[str]:
        raise OSError("stub read failure")

    with monkeypatch.context() as scoped:
        scoped.setattr(job_send_scope, "off_user_ids", fail)

        enriched = await enrichment.enrich_batch(get_memory_sessionmaker())

    assert (enriched, _sent(embedders), await _stored()) == (0, [], [])
    assert _no_embed_failure_was_recorded()
    assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 1


async def test_a_switch_off_after_the_selection_stops_the_reembed(embedders, monkeypatch):
    await _person("off")
    await _memories("off")
    _switch_off_after(monkeypatch, session_memory, "fetch_embedding_stale")

    written = await enrichment.reembed_batch(get_memory_sessionmaker(), chunk_backfill=False)

    assert (written, _sent(embedders), await _stored()) == (0, [], [("off", None, 0, None)])
    assert _no_embed_failure_was_recorded()


async def test_the_row_fallback_skips_the_off_user_and_charges_nothing(embedders):
    await _person("on")
    await _person("off")
    await _memories("on", "off")  # The newest row, of "off", goes first.

    async def reject_the_batch(texts: list[str]) -> int:
        if len(texts) == 1:
            return 200
        await _switch("off", on=False)
        return 422

    embedders.on_request = reject_the_batch

    written = await enrichment.reembed_batch(get_memory_sessionmaker(), chunk_backfill=False)

    assert _sent(embedders) == [[_text("off", 1), _text("on", 0)], [_text("on", 0)]]
    assert (written, await _stored()) == (1, [("on", MODEL, 0, None), ("off", None, 0, None)])


async def test_a_switch_off_after_the_selection_stops_the_chunks_of_that_user(
    embedders, monkeypatch
):
    await _person("on")
    await _person("off")
    await _memories("off", "on", embedded=True)
    _switch_off_after(monkeypatch, session_memory, "fetch_chunk_stale")

    chunked = await enrichment._backfill_chunks(
        get_memory_sessionmaker(), embedder=embedders.router, model=MODEL
    )

    async with get_memory_sessionmaker()() as session:
        owners = list(await session.scalars(select(SessionMemoryChunk.userId)))
    assert (chunked, _sent(embedders), owners) == (1, [[_text("on", 1)]], ["on"])


async def test_a_deep_memory_forbid_alone_is_still_enriched(embedders):
    await _person("forbidden", **_DEEP_FORBID)
    await _turns("forbidden")

    assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 1

    assert _sent(embedders) == [[_text("forbidden", 0)]]


async def test_with_auth_off_an_off_row_changes_nothing(embedders, monkeypatch):
    await _person("off", memorySelfEnabled=False)
    await _turns("off")
    monkeypatch.setenv("AUTH_ENABLED", "false")
    reset_settings_caches()

    assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 1

    assert _sent(embedders) == [[_text("off", 0)]]


async def test_an_org_that_goes_off_and_on_again_loses_no_turn(embedders, monkeypatch):
    now = [10_000.0]
    monkeypatch.setattr(backlog_cursor, "_clock", lambda: now[0])
    monkeypatch.setenv("MEMORY_ENRICHMENT_RESCAN_MINUTES", "1440")
    reset_settings_caches()

    async def org(*, on: bool, org_id: str = "acme") -> None:
        async with get_memory_sessionmaker()() as session, session.begin():
            await principals.upsert_org(session, OrgSnapshot(org_id, memoryEnabled=on, active=True))

    await org(on=True, org_id="aaa")  # The switched org is not the first org row.
    await org(on=False)
    await _person("member", orgId="acme")
    await _turns("member")
    sm = get_memory_sessionmaker()
    assert await enrichment.enrich_batch(sm) == 0
    now[0] += backlog_cursor.SETTLE_SECONDS
    assert await enrichment.enrich_batch(sm) == 0
    async with sm() as session:
        turn_id = await session.scalar(select(MemoryCaptureTurn.id))
    assert backlog_cursor._state.after_id == turn_id  # The cursor is past the turn.

    await org(on=True)

    assert await enrichment.enrich_batch(sm) == 1
