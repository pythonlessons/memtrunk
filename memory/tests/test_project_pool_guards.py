"""One test for each guard of the pool check: what it reads, when it reads and what it refuses."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import delete, event, select

from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import loop_reading, recall_injection, share_check
from memtrunk_memory.injection.ledger_erase import RowSources, ShareRecord, erase_number
from memtrunk_memory.repositories import memory_project_share, principals
from memtrunk_memory.shared import extensions, knob_store, settings_store
from memtrunk_memory.shared.models import MemoryInjectionEvent, MemorySetting
from memtrunk_memory.shared.platform.engine import get_memory_engine, get_memory_sessionmaker
from tests.project_pool_support import (
    ANN,
    BOB,
    CHANGES,
    FIRST,
    MINE,
    ask,
    hop,
    ids_of,
    leave,
    mine,
    saved,
    sent,
    setup,
    stored_ids,
    theirs,
    tool_recall,
    tool_text,
    write_principal,
)
from tests.settings_support import enable_auth
from tests.test_ledger_erase_forms import _checked_purge, _Gate, _principal
from tests.test_recall_loop_scope import (  # noqa: F401
    OTHER_PROJECT,
    PROJECT,
    QUESTION,
    _row,
    _seed,
    providers,
)

CAT = "cat"
ELSEWHERE = "/work/elsewhere"
LATE = "zq-theirs late"


def _statements() -> tuple[list[str], Any]:
    """Each statement that the engine runs from now on, and the call that stops the record."""
    seen: list[str] = []
    engine = get_memory_engine().sync_engine

    def record(_conn: Any, _cursor: Any, statement: str, *_args: Any) -> None:
        seen.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    return seen, lambda: event.remove(engine, "before_cursor_execute", record)


def _save_late_entry() -> None:
    """Another request saves a block with a row of ANN that no check of this one passed."""
    share = ShareRecord(ANN, PROJECT, "/work/unchecked")
    assert ledger_module.append_entry(
        user_id=BOB,
        pin_key="pin",
        entry=ledger_module.LedgerEntry(
            turn_index=0,
            role="user",
            turn_hash=ledger_module.canonical_turn_hash(FIRST),
            text=LATE,
        ),
        messages_len=1,
        anchor_hash=ledger_module.canonical_turn_hash(FIRST),
        sources=RowSources({ANN}, erase_number(), (), {share}),
    )


async def _add_cat(db: Any, project: str = PROJECT, marker: str = "cats") -> None:
    await principals.upsert_principal(db, _principal(CAT))
    await memory_project_share.join(db, project, CAT)
    await db.commit()
    await _seed(db, _row(marker, user_id=CAT, session_id="s-cat", project=project))


async def test_no_records_need_no_statement(db_session):
    await setup(db_session)
    seen, stop = _statements()

    assert await share_check.shares_hold(BOB, set()) is True

    stop()
    assert seen == []


@pytest.mark.parametrize(
    "knobs",
    [{"memoryProjectSharingEnabled": False}, {"memoryCrossProject": True}],
    ids=["switch-off", "cross-project"],
)
async def test_records_while_recall_pools_nobody_need_no_statement(db_session, knobs):
    await setup(db_session)
    await knob_store.set_knobs(knobs)
    seen, stop = _statements()

    assert await share_check.shares_hold(BOB, {ShareRecord(ANN, PROJECT, PROJECT)}) is False

    stop()
    assert seen == []


async def test_a_row_of_a_project_that_the_member_no_longer_links(db_session):
    await setup(db_session, rows=False)
    await _seed(db_session, _row("linked", user_id=ANN, session_id="s-ann", project=OTHER_PROJECT))
    await write_principal(ANN, links={PROJECT: "git:shared", OTHER_PROJECT: "git:shared"})
    assert "zq-linked" in sent(await ask())
    assert "zq-linked" in sent(await ask(later=True))

    await write_principal(ANN)

    assert "zq-linked" not in sent(await ask(later=True, is_side_request=True))
    assert "zq-linked" not in sent(await ask(later=True)) + saved()


async def test_a_saved_hop_block_is_replayed_while_the_pool_holds(db_session):
    await setup(db_session)
    await _hold_a_shared_hop_entry()

    assert theirs(sent(await ask(later=True, is_side_request=True)))


async def test_an_uncovered_block_saved_during_the_check_is_not_sent(install_session, monkeypatch):
    await setup(install_session)
    enable_auth(monkeypatch)
    await ask(proxy_memory_enabled=True)
    gate = _Gate(monkeypatch, share_check, "_members_now")

    async def save() -> None:
        assert ledger_module.append_hop_entry(
            user_id=BOB, pin_key="pin", turn_index=0, messages=[FIRST], text=LATE
        )

    reply = await gate.run(ask(later=True, proxy_memory_enabled=True), save)

    assert LATE not in sent(reply) + saved()


@pytest.mark.parametrize("pooled", [True, False], ids=["pool-of-own-rows", "no-pool"])
async def test_a_session_with_own_rows_sends_the_statements_of_a_recall_without_a_check(
    db_session, monkeypatch, pooled
):
    await setup(db_session, rows=False)
    await _seed(db_session, _row(MINE, user_id=BOB, session_id="s-bob"))
    if not pooled:
        await leave(BOB)

    async def run(pin: str) -> list[str]:
        seen, stop = _statements()
        reply = await ask(pin=pin)
        await ask(pin=pin, later=True)
        await ask(pin=pin, later=True, is_side_request=True)
        await tool_recall()
        stop()
        assert mine(sent(reply))
        return sorted(s for s in seen if s.lstrip().startswith("SELECT"))

    checked = await run("warm"), await run("first")

    async def holds(*_args: Any, **_kwargs: Any) -> bool:
        return True

    async def as_given(*_args: Any, ctx: Any, **_kwargs: Any) -> tuple[set[Any], bool, Any]:
        return set(), True, ctx

    async def unchecked(_request: Any, ctx: Any, *, own_rows_only: bool, scope: Any) -> Any:
        return ctx

    monkeypatch.setattr(recall_injection, "shares_hold", holds)
    monkeypatch.setattr(recall_injection, "check_recalled_block", as_given)
    monkeypatch.setattr(recall_injection, "checked_context", unchecked)
    monkeypatch.setattr(share_check, "shares_hold", holds)

    assert await run("second") == checked[1]


async def test_a_replay_reads_the_pool_once(db_session, monkeypatch):
    await setup(db_session)
    await ask()
    reads: list[str] = []
    real = memory_project_share.org_members

    async def counted(session: Any, project: str, user_id: str) -> Any:
        reads.append(project)
        return await real(session, project, user_id)

    monkeypatch.setattr(memory_project_share, "org_members", counted)

    assert theirs(sent(await ask(later=True)))
    assert reads == [PROJECT]


async def test_a_second_build_on_one_request_reads_the_pool_again(db_session):
    await setup(db_session)
    request = SimpleNamespace(state=SimpleNamespace())

    async def build(messages: list[Any]) -> str:
        recalled = await recall_injection._build_recalled_memory(
            request,
            lambda: QUESTION,
            BOB,
            PROJECT,
            pin_key="pin",
            messages=messages,
            attribution_session_id="pin",
        )
        await recall_injection.drain_pending_writes()
        return "".join(entry.text for entry in recalled.replay)

    assert theirs(await build([FIRST]))
    await leave(ANN)

    assert not theirs(await build([FIRST]))


@pytest.mark.parametrize("side", [False, True], ids=["main", "side"])
async def test_a_block_saved_during_the_check_is_not_sent(install_session, monkeypatch, side):
    await setup(install_session)
    await ask()
    gate = _Gate(monkeypatch, share_check, "_members_now")

    async def save() -> None:
        _save_late_entry()

    reply = await gate.run(ask(later=True, is_side_request=side), save)

    assert LATE not in sent(reply)
    # A side request sends what it checked. A normal request drops the changed block as a whole.
    assert theirs(sent(reply)) is side
    assert (LATE in saved()) is side


async def _hold_a_shared_hop_entry() -> None:
    """A ledger of BOB with a row of ANN and no recall yet, as a hop leaves it."""
    first = await ask(query_text="")
    assert theirs((await hop(first)).rendered or "")
    assert theirs(saved())


async def test_a_change_during_a_recall_drops_the_saved_hop_block_too(install_session, monkeypatch):
    await setup(install_session)
    await _hold_a_shared_hop_entry()
    gate = _Gate(monkeypatch, recall_injection, "recall")

    reply = await gate.run(ask(later=True), CHANGES["member_leaves"])

    assert not theirs(sent(reply) + saved())


@pytest.mark.parametrize("new_shares", [False, True], ids=["own-block", "shared-block"])
async def test_a_failed_saved_block_holds_back_a_new_block_only_when_it_shares(
    db_session, new_shares
):
    await setup(db_session)
    await _hold_a_shared_hop_entry()
    ledger = ledger_module.peek_ledger(user_id=BOB, pin_key="pin")
    ctx = recall_injection._LedgerContext(BOB, "pin", [FIRST], 0, ledger)
    await leave(ANN)
    shares = {ShareRecord(ANN, PROJECT, PROJECT)} if new_shares else set()

    holds, kept = await share_check.check_before_send(BOB, shares, ctx)

    assert holds is not new_shares
    assert kept is not None and kept.ledger is None
    assert not saved()


@pytest.mark.parametrize("auth", [True, False], ids=["auth", "local"])
@pytest.mark.parametrize("sources", ["none", "owners-without-records"])
async def test_a_saved_block_that_no_record_covers(db_session, monkeypatch, auth, sources):
    await setup(db_session)
    enable_auth(monkeypatch, auth)
    await ask(proxy_memory_enabled=True)
    given = None if sources == "none" else RowSources({ANN}, erase_number())
    assert ledger_module.append_hop_entry(
        user_id=BOB, pin_key="pin", turn_index=0, messages=[FIRST], text=LATE, sources=given
    )
    ledger_module.peek_ledger(user_id=BOB, pin_key="pin").shares.clear()
    ledger_module.peek_ledger(user_id=BOB, pin_key="pin").owners.discard(ANN)
    if sources != "none":
        ledger_module.peek_ledger(user_id=BOB, pin_key="pin").owners.add(ANN)

    side = sent(await ask(later=True, is_side_request=True, proxy_memory_enabled=True))
    reply = sent(await ask(later=True, proxy_memory_enabled=True))

    assert (LATE in side, LATE in reply) == ((sources == "none" and not auth),) * 2
    assert mine(reply)


_REMOVED = "removed"


@pytest.mark.parametrize(
    "stored",
    [False, "yes", 1, None, {}, _REMOVED],
    ids=["off", "word", "number", "null", "object", _REMOVED],
)
async def test_a_stored_switch_that_another_process_wrote_counts(db_session, stored):
    await setup(db_session)
    await ask()
    async with get_memory_sessionmaker()() as session, session.begin():
        key = "memoryProjectSharingEnabled"
        if stored == _REMOVED:
            await session.execute(delete(MemorySetting).where(MemorySetting.key == key))
        else:
            await settings_store.upsert_key(session, key, stored)

    assert not theirs(sent(await ask(later=True, is_side_request=True)))
    reply = sent(await ask(later=True))
    assert not theirs(reply) and mine(reply)


def _fail(monkeypatch: pytest.MonkeyPatch, module: Any, name: str) -> None:
    async def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("down")

    monkeypatch.setattr(module, name, broken)


async def _use(use: str, first: Any) -> str:
    """The text that one use of the shared memory gives BOB."""
    if use == "replay":
        return sent(await ask(later=True))
    if use == "side":
        return sent(await ask(later=True, is_side_request=True))
    if use == "recall":
        return sent(await ask(pin="fresh"))
    if use == "tool":
        return tool_text(await tool_recall())
    return (await hop(first, pin=None)).rendered or ""


USES = ["replay", "side", "recall", "tool", "hop"]


@pytest.mark.parametrize("use", USES)
async def test_a_pool_that_cannot_be_read_keeps_the_own_memory(db_session, monkeypatch, use):
    await setup(db_session)
    first = await ask(pin="loop")
    await ask()
    _fail(monkeypatch, memory_project_share, "org_members")

    text = await _use(use, first)

    assert not theirs(text)
    assert mine(text) is (use != "side")  # a side request runs no recall of its own


@pytest.mark.parametrize("use", USES)
async def test_a_check_that_cannot_run_sends_nothing_of_the_member(db_session, monkeypatch, use):
    await setup(db_session)
    first = await ask(pin="loop")
    await ask()
    _fail(monkeypatch, settings_store, "get_many")

    text = await _use(use, first)

    assert not theirs(text)
    # The search can still pool here, so the whole new block is refused. A hop shows the own rows.
    assert mine(text) is (use == "hop")


def _spy_search(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    real = loop_reading.recall

    async def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return await real(*args, **kwargs)

    monkeypatch.setattr(loop_reading, "recall", spy)
    return calls


async def test_a_hop_searches_only_the_members_of_the_pool_now(db_session, monkeypatch):
    await setup(db_session)
    await _add_cat(db_session)
    loop_reply = await ask(pin="loop")
    await leave(ANN)
    calls = _spy_search(monkeypatch)

    rendered = (await hop(loop_reply, pin=None)).rendered or ""

    assert calls[0]["user_id"] == [BOB, CAT]
    assert set(calls[0]["share_authorized_projects"]) == {BOB, CAT}
    assert "zq-cats" in rendered and mine(rendered) and not theirs(rendered)


async def test_a_hop_searches_no_member_of_a_pool_outside_its_projects(db_session, monkeypatch):
    await setup(db_session)
    await _add_cat(db_session, ELSEWHERE)
    await memory_project_share.join(db_session, ELSEWHERE, BOB)
    await db_session.commit()
    loop_reply = await ask(pin="loop")
    calls = _spy_search(monkeypatch)

    await hop(loop_reply, pin=None, user_id=[BOB, ANN, CAT])

    assert calls[0]["user_id"] == [BOB, ANN]


async def test_a_hop_never_adds_a_key_to_what_its_caller_names(db_session, monkeypatch):
    await setup(db_session)
    loop_reply = await ask(pin="loop")
    await write_principal(ANN, links={PROJECT: "git:shared", OTHER_PROJECT: "git:shared"})
    calls = _spy_search(monkeypatch)

    await hop(loop_reply, pin=None, share_authorized_projects={BOB: [PROJECT], ANN: [ELSEWHERE]})
    await hop(loop_reply, pin=None, share_authorized_projects={BOB: [PROJECT], ANN: [PROJECT]})

    assert [call["share_authorized_projects"][ANN] for call in calls] == [set(), {PROJECT}]


async def test_a_hop_with_the_switch_off_searches_the_caller_alone(db_session, monkeypatch):
    await setup(db_session)
    loop_reply = await ask(pin="loop")
    async with get_memory_sessionmaker()() as session, session.begin():
        key = "memoryProjectSharingEnabled"
        await settings_store.upsert_key(session, key, False)  # as another process does
    calls = _spy_search(monkeypatch)

    await hop(loop_reply, pin=None)

    assert calls[0]["user_id"] == [BOB]


@pytest.mark.parametrize("member_left", [True, False], ids=["left", "in-pool"])
async def test_a_hop_holds_the_caller_to_the_keys_that_the_caller_names(db_session, member_left):
    await setup(db_session)
    await _seed(db_session, _row("aside", user_id=BOB, session_id="s-aside", project=ELSEWHERE))
    loop_reply = await ask(pin="loop")
    if member_left:
        await leave(ANN)

    rendered = (await hop(loop_reply, pin=None, project=[PROJECT, ELSEWHERE])).rendered or ""

    assert mine(rendered) and "zq-aside" not in rendered


async def test_a_hop_shows_no_row_without_an_owner_in_a_pool(db_session, monkeypatch):
    await setup(db_session)
    loop_reply = await ask(pin="loop")

    async def ownerless(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        row = {"id": 999_999, "content": "zq-nobody", "project": PROJECT, "role": "user"}
        return [row | {"ts": "2026-01-01T00:00:00.000Z", "tier": "episodic", "score": 1.0}]

    monkeypatch.setattr(loop_reading, "recall", ownerless)

    assert (await hop(loop_reply, pin=None)).rendered is None


async def test_a_hop_with_one_owner_reads_no_pool(db_session, monkeypatch):
    await setup(db_session)

    async def unread(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("no pool read")

    monkeypatch.setattr(share_check, "_members_now", unread)

    for user_id in (BOB, [BOB]):
        pool = await share_check.current_hop_pool(user_id, PROJECT, None)
        assert (pool.users, pool.authorized) == (user_id, None)


async def test_an_erase_during_the_check_of_a_tool_recall_returns_nothing(
    install_session, monkeypatch
):
    await setup(install_session)
    gate = _Gate(monkeypatch, recall_injection, "shares_hold")

    result = await gate.run(tool_recall(), lambda: _checked_purge(ANN))

    assert not theirs(tool_text(result))


async def test_an_erase_during_the_check_of_a_recall_sends_nothing(install_session, monkeypatch):
    await setup(install_session)
    gate = _Gate(monkeypatch, recall_injection, "check_recalled_block")

    reply = await gate.run(ask(), lambda: _checked_purge(ANN))

    assert not theirs(sent(reply) + saved())


async def test_an_erase_during_the_check_of_a_hop_returns_nothing(install_session, monkeypatch):
    await setup(install_session)
    loop_reply = await ask(pin="loop")
    gate = _Gate(monkeypatch, share_check.HopPool, "admit")

    result = await gate.run(hop(loop_reply, pin=None), lambda: _checked_purge(ANN))

    assert not theirs(result.rendered or "")


async def test_a_refused_block_stores_no_id_and_reads_as_abstained(install_session, monkeypatch):
    await setup(install_session)
    gate = _Gate(monkeypatch, recall_injection, "recall")

    await gate.run(ask(), CHANGES["member_leaves"])

    assert await stored_ids() == set()
    async with get_memory_sessionmaker()() as session:
        events = (await session.scalars(select(MemoryInjectionEvent))).all()
    assert [(e.outcome, e.rowCount, e.injectedChars, e.topRelevance) for e in events] == [
        ("abstained", 0, 0, None)
    ]
    ledger = ledger_module.peek_ledger(user_id=BOB, pin_key="pin")
    assert ledger is None or not ledger.eager_recall_done


@pytest.mark.parametrize("change", [None, "member_leaves"], ids=["holds", "fails"])
async def test_the_rows_that_the_in_block_drop_removed_are_checked(
    install_session, monkeypatch, change
):
    await setup(install_session)
    handed: list[Any] = []

    async def hook(evidence: Any) -> None:
        handed.extend(evidence.drops)

    async def drop_theirs(rows: list[dict[str, Any]], **_kwargs: Any) -> Any:
        other = [row for row in rows if row["userId"] == ANN]
        own = [row for row in rows if row["userId"] == BOB]
        drops = tuple(extensions.InblockDrop(row, own[0]["id"], 0.99) for row in other)
        return recall_injection.InblockDedupResult(own, {"v": 1, "t": 0.9}, drops)

    monkeypatch.setattr(extensions, "get_inblock_dropped", lambda: hook)
    monkeypatch.setattr(recall_injection, "apply_inblock_dedup", drop_theirs)
    gate = _Gate(monkeypatch, recall_injection, "recall")

    async def meanwhile() -> None:
        if change:
            await CHANGES[change]()

    await gate.run(ask(), meanwhile)
    await recall_injection.drain_pending_writes()

    assert bool(handed) is (change is None)
    async with get_memory_sessionmaker()() as session:
        events = (await session.scalars(select(MemoryInjectionEvent))).all()
    assert [event.inblockDedup is None for event in events] == [change is not None]
    if change is None:
        assert not await stored_ids() - (await ids_of(ANN) | await ids_of(BOB))
