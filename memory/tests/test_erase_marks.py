"""The erase marks without PostgreSQL: their rules, the save of a block and what SQLite runs.

The cases with two processes on one PostgreSQL database are in test_project_share_pg.py and
erase_mark_scenarios.py.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from sqlalchemy import event, select

from memtrunk_memory import api
from memtrunk_memory.admin.settings_view import memory_settings_view
from memtrunk_memory.injection import erase_marks, ledger_erase, recall_injection
from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.shared import knob_store, settings_store
from memtrunk_memory.shared.models import MemorySetting
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.project_pool_support import ANN, BOB, FIRST, ask, hop, sent, setup, theirs
from tests.test_recall_loop_scope import PROJECT, providers  # noqa: F401

_NONE: erase_marks.Marks = (None,) * 64


def _marks(**numbers: str) -> erase_marks.Marks:
    """Marks with a value at each given number, as in ``n9="x"``."""
    return tuple(numbers.get(f"n{number}") for number in range(64))


def test_the_number_of_a_user_is_the_same_in_each_process():
    assert [erase_marks.bucket(user) for user in ("ann", "bob", "user-7")] == [9, 1, 9]


@pytest.mark.parametrize(
    "held, now, users, same",
    [
        (None, None, ["ann"], True),
        (_NONE, None, None, True),
        (None, _NONE, ["ann"], False),
        (_NONE, erase_marks.FAILED, ["ann"], False),
        (_NONE, _NONE, ["ann"], True),
        (_NONE, _marks(n9="x"), ["ann"], False),
        (_NONE, _marks(n9="x"), ["bob"], True),
        (_marks(n9="x"), _marks(n9="x"), ["ann", "bob"], True),
        (_marks(n9="x"), _marks(n9="y"), ["bob", "ann"], False),
        (_NONE, _marks(n63="x"), None, False),
        (_marks(n63="x"), _marks(n63="x"), None, True),
    ],
)
def test_a_saved_block_holds_only_while_the_marks_of_its_users_are_the_same(held, now, users, same):
    assert erase_marks.unchanged(held, now, users) is same


@pytest.mark.parametrize("held, new", [(None, _NONE), (_NONE, None)])
def test_a_block_with_one_unknown_read_has_unknown_marks(held, new):
    assert erase_marks.merged(held, new) is None


@pytest.mark.parametrize("first, second", [("old", "new"), ("new", "old")])
def test_a_save_never_makes_the_marks_of_a_block_newer(first, second):
    for value in (first, second):
        sources = ledger_erase.RowSources(
            {ANN}, ledger_erase.erase_number(), marks=_marks(n9=value)
        )
        assert ledger_module.append_entry(
            user_id=BOB,
            pin_key="p",
            entry=ledger_module.LedgerEntry(turn_index=0, role="user", turn_hash="h", text="t"),
            messages_len=1,
            anchor_hash="h",
            sources=sources,
        )

    held = ledger_module.ensure_ledger(user_id=BOB, pin_key="p").marks

    assert not erase_marks.unchanged(held, _marks(n9="old"), [ANN])
    assert not erase_marks.unchanged(held, _marks(n9="new"), [ANN])
    assert erase_marks.unchanged(held, _marks(n9="old"), [BOB])


def test_a_write_with_a_failed_mark_read_is_refused():
    since = ledger_erase.erase_number()

    assert ledger_erase.is_stale(BOB, ledger_erase.RowSources((), since, marks=erase_marks.FAILED))
    assert not ledger_erase.is_stale(BOB, ledger_erase.RowSources((), since, marks=_NONE))


@pytest.fixture
def statements(db_engine) -> Iterator[list[str]]:
    """Each statement that the engine runs, with its parameters."""
    seen: list[str] = []

    def record(_conn: Any, _cursor: Any, statement: str, parameters: Any, *_: Any) -> None:
        seen.append(f"{statement} {parameters}")

    event.listen(db_engine.sync_engine, "before_cursor_execute", record)
    yield seen
    event.remove(db_engine.sync_engine, "before_cursor_execute", record)


async def test_sqlite_writes_and_reads_no_mark(db_session, statements):
    await setup(db_session)
    loop_reply = await ask()
    await ask(later=True)
    await ask(later=True, is_side_request=True)
    await hop(loop_reply)
    async with get_memory_sessionmaker()() as session, session.begin():
        api.clear_saved_blocks_on_commit(session, ANN)
    await api.purge_user(ANN)

    assert await erase_marks.read() is None
    assert statements and not [line for line in statements if "memoryEraseMark" in line]
    assert not [key for key in await _setting_keys() if key.startswith("memoryEraseMark")]


async def _setting_keys() -> list[str]:
    async with get_memory_sessionmaker()() as session:
        return list(await session.scalars(select(MemorySetting.key)))


async def test_a_mark_row_shows_in_no_settings_answer(db_session):
    async with get_memory_sessionmaker()() as session, session.begin():
        await settings_store.upsert_key(session, "memoryEraseMark.9", "a-mark-value")
    await knob_store.reload()

    answers = [
        knob_store.knob_snapshot(),
        await knob_store.set_knobs({"memoryLedgerEnabled": True}),
        memory_settings_view(knob_store.knob_snapshot()),
    ]

    text = json.dumps(answers, default=str)
    assert "memoryEraseMark" not in text and "a-mark-value" not in text
    assert "memoryEraseMark.9" in await _setting_keys()


async def test_the_public_function_clears_the_blocks_of_this_process(db_session):
    await setup(db_session)
    await ask()
    assert theirs(sent(await ask(later=True, is_side_request=True)))

    async with get_memory_sessionmaker()() as session, session.begin():
        api.clear_saved_blocks_on_commit(session, "nobody", ANN)
        assert ledger_module.peek_ledger(user_id=BOB, pin_key="pin") is not None

    assert ledger_module.peek_ledger(user_id=BOB, pin_key="pin") is None


async def test_a_block_with_an_older_read_that_is_saved_meanwhile_does_not_go_out(
    db_session, monkeypatch
):
    await setup(db_session)

    async def marks_now() -> erase_marks.Marks:
        return _marks(n9="now")

    real = recall_injection.recall

    async def another_request_saves(*args: Any, **kwargs: Any) -> Any:
        sources = ledger_erase.RowSources((), ledger_erase.erase_number(), marks=_NONE)
        assert ledger_module.append_entry(
            user_id=BOB,
            pin_key="pin",
            entry=ledger_module.LedgerEntry(
                turn_index=0,
                role="user",
                turn_hash=ledger_module.canonical_turn_hash(FIRST),
                text="older-block",
            ),
            messages_len=1,
            anchor_hash=ledger_module.canonical_turn_hash(FIRST),
            sources=sources,
        )
        return await real(*args, **kwargs)

    monkeypatch.setattr(erase_marks, "read", marks_now)
    monkeypatch.setattr(recall_injection, "recall", another_request_saves)

    reply = sent(await ask())

    assert theirs(reply) and "older-block" not in reply


async def test_an_erase_of_this_process_during_the_mark_read_sends_no_saved_block(
    db_session, monkeypatch
):
    await setup(db_session)
    await ask()

    async def erased_meanwhile() -> None:
        ledger_module.reset_owner(user_id=ANN)

    monkeypatch.setattr(erase_marks, "read", erased_meanwhile)

    assert sent(await ask(later=True, is_side_request=True, project=PROJECT)) == ""
