"""The owners of a ledger, the number of an erase and the refusal of a late write."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory import api
from memtrunk_memory.admin import sessions as admin_sessions
from memtrunk_memory.admin.envelope import AdminCall, MemoryAdminError
from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import ledger_erase, loop_reading, recall_injection
from memtrunk_memory.injection.inblock_dedup_step import InblockDedupResult
from memtrunk_memory.injection.ledger_erase import RowSources
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.repositories.session_erasure import SessionErasureConflict
from memtrunk_memory.shared.extensions import InblockDrop
from memtrunk_memory.shared.models import MemoryInjectionEvent
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.selection import NoSelection, Selection
from tests.test_ledger_erase_forms import (
    BYSTANDER,
    ERASED,
    FIRST,
    READER,
    _actor,
    _ask,
    _checked_delete_project,
    _checked_purge,
    _Gate,
    _held,
    _hold_pooled,
    _hop,
    _saved_text,
    _setup,
    _text,
)
from tests.test_recall_loop_scope import (  # noqa: F401
    OTHER_PROJECT,
    PROJECT,
    QUESTION,
    _configure,
    _found,
    _recall,
    _row,
    _seed,
    providers,
)

NOBODY = "user-nobody"


def _append(pin: str, *, sources: RowSources | None = None, user: str = READER) -> bool:
    return ledger_module.append_hop_entry(
        user_id=user, pin_key=pin, turn_index=0, messages=[FIRST], text="block", sources=sources
    )


def _erase(user: str) -> None:
    ledger_module.reset_owner(user_id=user)


async def test_a_write_with_no_owners_is_dropped_by_each_erase(db_session):
    assert _append("unknown")
    assert _append("known", sources=RowSources({READER}, ledger_erase.erase_number()))

    await api.purge_user(NOBODY)

    assert _held() == {(READER, "known")}


def test_the_user_of_a_ledger_always_counts_as_an_owner():
    assert _append("p", user=ERASED, sources=RowSources({READER}, ledger_erase.erase_number()))

    _erase(ERASED)

    assert _held() == set()


async def test_a_seeded_child_of_unknown_owners_is_unknown(db_session):
    assert _append("parent")
    child = ledger_module.seed_from_parent(
        user_id=READER, pin_key="child", parent_pin_key="parent", turn_index=0, messages=[FIRST]
    )
    assert child is not None and child.unknown_owners


async def test_a_ledger_seeds_after_an_erase_of_another_user(db_session):
    _erase(NOBODY)
    assert _append("parent", sources=RowSources(set(), ledger_erase.erase_number()))

    child = ledger_module.seed_from_parent(
        user_id=READER, pin_key="child", parent_pin_key="parent", turn_index=0, messages=[FIRST]
    )

    assert child is not None


def _fake_row(**fields: Any) -> dict[str, Any]:
    return {
        "id": 999_999,
        "userId": READER,
        "ts": "2026-01-01T00:00:00.000Z",
        "role": "user",
        "tier": "episodic",
        "content": "zq-fab",
        "score": 1.0,
    } | fields


@pytest.mark.parametrize("pooled", [True, False], ids=["pooled", "alone"])
async def test_a_row_with_no_owner_counts_for_each_user_of_the_scope(
    db_session, monkeypatch, pooled
):
    await _setup(db_session, pooled=pooled)

    async def ownerless(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [_fake_row(userId=None)]

    monkeypatch.setattr(recall_injection, "recall", ownerless)
    assert "zq-fab" in _text(await _ask(READER, "p"))

    _erase(ERASED)

    assert _held() == (set() if pooled else {(READER, "p")})


async def test_a_row_that_the_provider_made_counts_for_each_user_of_the_scope(
    db_session, monkeypatch
):
    await _setup(db_session)

    class Adds(NoSelection):
        async def select(self, ctx: Any, plan: Any) -> Selection:
            return Selection(rows=[_fake_row()])

    monkeypatch.setattr(recall_injection, "_selection_provider", Adds)
    assert "zq-fab" in _text(await _ask(READER, "p"))

    _erase(ERASED)

    assert _held() == set()


def test_only_the_rows_of_the_block_name_owners():
    shown, cut = _fake_row(id=1, userId=READER), _fake_row(id=2, userId=ERASED)

    owners, _ = ledger_erase.block_sources(
        delivered=[shown, cut],
        read=ledger_erase.read_keys([shown, cut]),
        rendered_ids=[1],
        scope_user_id=[READER, ERASED],
    )

    assert owners == {READER}


def test_a_row_with_no_id_counts_for_each_user_of_the_scope():
    row = _fake_row(id=None)

    owners, _ = ledger_erase.block_sources(
        delivered=[row], read={}, rendered_ids=[], scope_user_id=[READER, ERASED]
    )

    assert owners == {READER, ERASED}


async def _run_hop(sources: RowSources | None) -> str | None:
    return await loop_reading.run_hop(
        get_memory_sessionmaker(),
        user_id=[READER, ERASED],
        query=QUESTION,
        project=PROJECT,
        now=None,
        seen_ids=set(),
        share_authorized_projects={READER: [PROJECT], ERASED: [PROJECT]},
        cross_project=False,
        sources=sources,
        pool_project=PROJECT,
    )


async def test_a_library_hop_saves_the_owners_of_its_rows(db_session):
    await _setup(db_session)
    sources = RowSources()
    assert _found(await _run_hop(sources) or "", {"bee"})
    assert _append("p", sources=sources)

    _erase(BYSTANDER)
    assert _held() == {(READER, "p")}
    _erase(ERASED)
    assert _held() == set()


async def test_a_library_save_after_an_erase_of_an_owner_is_refused(db_session):
    await _setup(db_session)
    sources = RowSources()
    await _run_hop(sources)

    _erase(ERASED)

    assert not _append("p", sources=sources)
    assert _held() == set()


async def test_a_service_hop_saves_its_owners_after_an_erase_of_another_user(db_session):
    await _setup(db_session)
    _erase(NOBODY)
    assert (await _hop(pin="p")).rendered

    _erase(BYSTANDER)

    assert _held() == {(READER, "p")}


async def test_a_save_without_a_number_waits_ten_minutes_after_an_erase(db_session, monkeypatch):
    assert _append("before")
    _erase(NOBODY)

    assert not _append("soon")
    now = time.monotonic()
    monkeypatch.setattr(ledger_erase.time, "monotonic", lambda: now + 599)
    assert not _append("still-soon")
    monkeypatch.setattr(ledger_erase.time, "monotonic", lambda: now + 601)
    assert _append("later")


async def test_a_refused_remote_save_creates_no_ledger(db_session):
    since = ledger_erase.erase_number()
    _erase(ERASED)

    saved = ledger_module.append_remote_hop_entry(
        user_id=READER,
        pin_key="p",
        turn_index=0,
        turn_hash="h",
        anchor_hash="a",
        messages_len=1,
        text="block",
        new_ids=[1],
        sources=RowSources({ERASED}, since),
    )

    assert (saved, _held()) == (False, set())


def test_a_write_with_unknown_owners_is_refused_after_any_erase():
    since = ledger_erase.erase_number()
    assert not ledger_erase.is_stale(READER, RowSources(None, since))

    _erase(NOBODY)

    assert ledger_erase.is_stale(READER, RowSources(None, since))


@pytest.mark.parametrize(
    ("erased", "owner_of_row", "admitted"),
    [(READER, BYSTANDER, False), (ERASED, None, False), (NOBODY, BYSTANDER, True)],
    ids=["caller", "ownerless-row", "no-owner-erased"],
)
def test_a_hop_checks_the_caller_and_the_owner_of_each_row(erased, owner_of_row, admitted):
    since = ledger_erase.erase_number()
    _erase(erased)

    assert (
        ledger_erase.admit_hop(
            [{"userId": owner_of_row}], [READER, ERASED], since=since, sources=None
        )
        is admitted
    )


def test_a_dropped_record_of_an_erase_refuses(monkeypatch):
    monkeypatch.setattr(ledger_erase, "_MAX_ERASED_USERS", 2)
    since = ledger_erase.erase_number()
    for user in ("u1", "u2", "u3"):
        _erase(user)

    assert ledger_erase.is_stale(READER, RowSources({"u1"}, since))
    assert ledger_erase.is_stale(READER, RowSources(set(), since))
    assert not ledger_erase.is_stale(READER, RowSources({"u1"}, ledger_erase.erase_number()))
    assert len(ledger_erase._erased) == 2


async def test_a_failed_clear_drops_every_ledger_and_keeps_the_erase_result(
    db_session, monkeypatch
):
    await _setup(db_session)
    await _hold_pooled()
    await _ask(BYSTANDER, "other", project=OTHER_PROJECT)
    since = ledger_erase.erase_number()
    lines: list[str] = []

    def down(_outcome: str) -> None:
        raise RuntimeError("secret detail")

    monkeypatch.setattr(ledger_erase.metrics, "record_memory_ledger_outcome", down)
    monkeypatch.setattr(ledger_erase.logger, "error", lines.append)

    body = {"project": PROJECT, "sessionIds": ["s-b"]}
    result = await admin_sessions.erase_sessions(_actor(ERASED), AdminCall(body=body))

    assert sorted(result.body) == ["deleted", "spansOtherProjects"]
    assert _held() == set()
    assert ledger_erase.is_stale(BYSTANDER, RowSources(set(), since))
    assert lines == ["[memory] ledger clear failed, dropping all ledgers: RuntimeError"]


async def test_two_deletes_in_one_transaction_clear_once(db_session, monkeypatch):
    await _setup(db_session)
    cleared: list[set[str]] = []
    monkeypatch.setattr(ledger_erase, "drop_owners", lambda users: cleared.append(set(users)))

    async with get_memory_sessionmaker()() as session:
        await api.session_memory_delete_by_project(session, user_id=ERASED, project=PROJECT)
        await api.session_memory_delete_null_project(session, user_id=ERASED)
        await session.commit()
        await session.execute(select(1))
        await session.commit()

    assert cleared == [{ERASED}]


async def test_a_released_savepoint_and_an_outer_rollback_clear_nothing(db_session):
    await _setup(db_session)
    await _hold_pooled()

    async with get_memory_sessionmaker()() as session:
        async with session.begin_nested():
            await api.session_memory_delete_by_project(session, user_id=ERASED, project=PROJECT)
        await session.rollback()

    assert _held() == {(READER, "pooled")}


async def test_a_directive_saved_after_an_erase_keeps_known_owners(db_session):
    await _setup(db_session, memoryMechanismNoteInSystem=False)
    _erase(NOBODY)
    await _recall(user_id=READER, pin_key="tool", attribution_session_id="tool", messages=[FIRST])
    assert _held() == {(READER, "tool")}

    _erase(BYSTANDER)

    assert _held() == {(READER, "tool")}


async def test_an_evicted_ledger_still_replays_when_no_erase_ran(db_session, monkeypatch):
    await _setup(db_session)
    await _hold_pooled()
    scope = recall_injection._recall_scope

    async def evict(*args: Any) -> Any:
        ledger_module.reset_ledger(user_id=READER, pin_key="pooled")
        return await scope(*args)

    monkeypatch.setattr(recall_injection, "_recall_scope", evict)

    assert _found(_text(await _ask(READER, "pooled", later=True)), {"bee"})


def _erase_from_a_thread(monkeypatch: pytest.MonkeyPatch) -> list[threading.Thread]:
    """Start an erase on another thread right after the first check of a write. The thread gets
    200 ms, so that an erase that no lock holds back ends before the write."""
    threads: list[threading.Thread] = []
    check = ledger_erase.is_stale

    def checked(user_id: str, sources: RowSources) -> bool:
        stale = check(user_id, sources)
        if not threads:
            threads.append(threading.Thread(target=_erase, args=(ERASED,)))
            threads[0].start()
            threads[0].join(0.2)
        return stale

    monkeypatch.setattr(ledger_erase, "is_stale", checked)
    return threads


def test_an_erase_on_another_thread_waits_for_the_write(monkeypatch):
    sources = RowSources({ERASED}, ledger_erase.erase_number())
    threads = _erase_from_a_thread(monkeypatch)

    assert _append("p", sources=sources)
    threads[0].join(30)

    assert _held() == set()


async def test_an_erase_on_another_thread_waits_for_the_recall_to_save(db_session, monkeypatch):
    await _setup(db_session)
    threads = _erase_from_a_thread(monkeypatch)

    reply = await _ask(READER, "p")
    threads[0].join(30)

    # The check and the save are one step, so the store never refuses a block that is sent.
    assert reply.block is None and _found(_text(reply), {"bee"})
    assert _held() == set()


async def _mcp_recall() -> dict[str, Any]:
    result = await recall_injection.execute_mcp_recall(
        user_id=READER, query=QUESTION, project=PROJECT
    )
    await recall_injection.drain_pending_writes()
    return result


@pytest.mark.parametrize(
    ("erased", "sent"), [(ERASED, set()), (BYSTANDER, {"bee"})], ids=["owner", "other-user"]
)
async def test_an_mcp_recall_in_flight_returns_nothing_of_the_erased_user(
    install_session, monkeypatch, erased, sent
):
    await _setup(install_session)
    gate = _Gate(monkeypatch, recall_injection, "recall")
    stored: list[Any] = []
    persist = recall_injection._persist_mcp_recall

    async def spy(**kwargs: Any) -> None:
        stored.extend(kwargs["rows"])
        await persist(**kwargs)

    monkeypatch.setattr(recall_injection, "_persist_mcp_recall", spy)

    result = await gate.run(_mcp_recall(), lambda: _checked_purge(erased))

    assert _found(result["formatted"], {"bee"}) == sent
    assert _found("".join(item["content"] for item in result["items"]), {"bee"}) == sent
    assert bool(stored) == bool(sent)


async def test_an_mcp_recall_in_flight_keeps_its_selection_field(install_session, monkeypatch):
    await _setup(install_session)

    async def provider() -> object:
        return object()

    field = {"applied": True, "pool": 1, "kept": 1}

    async def erase_during_the_gate(*_args: Any, **_kwargs: Any) -> Any:
        await _checked_purge(ERASED)
        return [{"id": 1, "userId": ERASED, "content": "x", "ts": "", "role": "user"}], False, field

    monkeypatch.setattr(recall_injection, "_mcp_local_provider", provider)
    monkeypatch.setattr(recall_injection, "_mcp_gate", erase_during_the_gate)

    result = await _mcp_recall()

    assert result["items"] == [] and result["formatted"] == ""
    assert result["selection"] == field | {"kept": 0}


def _spy_on_row_consumers(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """The names of the consumers that one recall calls after its erase check."""
    called: set[str] = set()

    class Provider(NoSelection):
        async def select(self, ctx: Any, plan: Any) -> Selection:
            return Selection(rows=ctx.rows, experiment={"arm": "a"}, snapshot={"n": 1})

        def snapshot(self, ctx: Any) -> dict[str, Any]:
            called.add("snapshot")
            return {"n": 2}

        async def score_control(self, *_args: Any) -> None:
            called.add("score_control")

    def recorder(name: str) -> Any:
        async def record(*_args: Any, **_kwargs: Any) -> None:
            called.add(name)

        return record

    async def dedup(rows: list[dict[str, Any]], **_kwargs: Any) -> InblockDedupResult:
        return InblockDedupResult(rows, {"v": 1, "t": 0.9}, (InblockDrop(rows[0], 1, 0.99),))

    monkeypatch.setattr(recall_injection, "_selection_provider", Provider)
    monkeypatch.setattr(recall_injection, "apply_inblock_dedup", dedup)
    monkeypatch.setattr(
        recall_injection.extensions, "get_inblock_dropped", lambda: recorder("dropped_hook")
    )
    monkeypatch.setattr(recall_injection, "capture_requested", lambda *_a, **_k: True)
    monkeypatch.setattr(recall_injection, "_persist_recall_query", recorder("query_record"))
    monkeypatch.setattr(session_memory, "record_access", recorder("access_bump"))
    return called


_ROW_CONSUMERS = {"snapshot", "score_control", "dropped_hook", "query_record", "access_bump"}


@pytest.mark.parametrize("erased", [True, False], ids=["refused", "sent"])
async def test_a_refused_recall_calls_no_consumer_of_its_rows(install_session, monkeypatch, erased):
    await _setup(install_session)
    called = _spy_on_row_consumers(monkeypatch)
    gate = _Gate(monkeypatch, recall_injection, "recall")

    async def meanwhile() -> None:
        if erased:
            await _checked_delete_project()

    await gate.run(_ask(READER, "p"), meanwhile)

    event = (await install_session.scalars(select(MemoryInjectionEvent))).one()
    if erased:
        assert called == set()
        assert (event.outcome, event.injectedChars) == ("abstained", 0)
        assert (event.candidateFeatures, event.selectorExperiment) == (None, None)
    else:
        assert called == _ROW_CONSUMERS
        assert event.outcome == "injected" and event.injectedChars > 0


@pytest.mark.parametrize("ledger", [True, False], ids=["ledger", "no-ledger"])
async def test_a_refused_recall_marks_no_row_as_seen(install_session, monkeypatch, ledger):
    await _setup(install_session)
    await _configure(memoryLedgerEnabled=ledger, memoryProjectSharingEnabled=True)
    await _seed(install_session, _row("own", user_id=READER, session_id="s-own"))
    gate = _Gate(monkeypatch, recall_injection, "recall")

    reply = await gate.run(_ask(READER, "p"), _checked_delete_project)

    assert reply.block is None and reply.loop is not None
    assert reply.loop["seen_ids"] == []


async def test_a_row_that_the_provider_edits_in_place_counts_for_each_user_of_the_scope(
    db_session, monkeypatch
):
    await _setup(db_session)
    await _seed(db_session, _row("own", user_id=READER, session_id="s-own"))

    class Merges(NoSelection):
        async def select(self, ctx: Any, plan: Any) -> Selection:
            by_owner = {row["userId"]: row for row in ctx.rows}
            by_owner[READER]["content"] += " " + by_owner[ERASED]["content"]
            return Selection(rows=[by_owner[READER]])

    monkeypatch.setattr(recall_injection, "_selection_provider", Merges)
    assert _found(_text(await _ask(READER, "p")), {"bee"})

    _erase(ERASED)

    assert not _found(_saved_text(READER, "p"), {"bee"})


@pytest.mark.parametrize(
    ("error", "raised", "kept"),
    [(SessionErasureConflict(), MemoryAdminError, True), (RuntimeError("x"), RuntimeError, False)],
    ids=["certain-rollback", "other-failure"],
)
async def test_only_a_certain_rollback_of_a_session_removal_keeps_the_ledgers(
    db_session, monkeypatch, error, raised, kept
):
    await _setup(db_session)
    await _hold_pooled()

    async def failing(*_args: Any, **_kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(admin_sessions, "remove", failing)
    body = {"project": PROJECT, "sessionIds": ["s-b"]}

    with pytest.raises(raised):
        await admin_sessions.erase_sessions(_actor(ERASED), AdminCall(body=body))

    assert _held() == ({(READER, "pooled")} if kept else set())
