"""Live PostgreSQL proof of how an erase writes its marks and how a request reads them.

Runs only when MEMTRUNK_TEST_PG_DIRECT_URL is set. It uses the two processes of
test_project_share_pg.py, which holds the cases of the saved blocks.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterator
from typing import Any

import pytest
from sqlalchemy import event, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memtrunk_memory import api
from memtrunk_memory.injection import erase_marks, ledger_erase
from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.shared.models import MemorySetting
from memtrunk_memory.shared.platform import engine as db_engine
from tests.project_pool_support import ANN, BOB, ask, hop, mine, sent, theirs, tool_recall
from tests.test_project_share_pg import (  # noqa: F401
    _elsewhere,
    _mark,
    _Processes,
    _side,
    processes,
    schema_template,
)
from tests.test_recall_loop_scope import PROJECT, _row, _seed, providers  # noqa: F401

pytestmark = pytest.mark.skipif(
    not os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL"),
    reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)",
)

# It has the mark number of ANN.
SAME_NUMBER_AS_ANN = "user-7"


class _Statements:
    """The statements that write or read a mark on the engine of the serving process."""

    def __init__(self) -> None:
        self.all: list[tuple[str, str]] = []

    def record(self, _conn: Any, _cursor: Any, statement: str, parameters: Any, *_: Any) -> None:
        self.all.append((statement, str(parameters)))

    @property
    def writes(self) -> list[str]:
        return [p for s, p in self.all if s.startswith("INSERT") and "memoryEraseMark" in p]

    @property
    def reads(self) -> list[str]:
        return [p for s, p in self.all if s.startswith("SELECT") and "memoryEraseMark.63" in p]


@pytest.fixture
def statements(processes: _Processes) -> Iterator[_Statements]:  # noqa: F811
    seen = _Statements()
    engine = processes.serving.engine.sync_engine
    event.listen(engine, "before_cursor_execute", seen.record)
    yield seen
    event.remove(engine, "before_cursor_execute", seen.record)


def _sessions() -> async_sessionmaker[AsyncSession]:
    """The sessionmaker of the process that runs now."""
    return db_engine.get_memory_sessionmaker()


async def _clear(*user_ids: str) -> None:
    async with _sessions()() as session, session.begin():
        api.clear_saved_blocks_on_commit(session, *user_ids)


async def test_two_users_with_one_number_share_one_mark(processes, statements) -> None:  # noqa: F811
    first = sent(await ask())

    await _elsewhere(processes, lambda: _clear(SAME_NUMBER_AS_ANN))

    assert theirs(first) and await _side() == ""
    await _clear(ANN, SAME_NUMBER_AS_ANN)
    assert await _mark(ANN) == await _mark(SAME_NUMBER_AS_ANN) is not None


async def test_a_block_with_unknown_owners_is_dropped_by_any_erase(processes) -> None:  # noqa: F811
    first = sent(await ask())
    ledger_module.ensure_ledger(user_id=BOB, pin_key="pin").unknown_owners = True
    assert await _side() == first

    await _elsewhere(processes, lambda: _clear("user-0"))

    assert await _side() == ""


async def test_the_public_function_covers_rows_that_a_host_deletes_itself(
    processes,  # noqa: F811
) -> None:
    await ask()

    async def host_delete() -> None:
        async with _sessions()() as session, session.begin():
            await session.execute(text("""DELETE FROM session_memory WHERE "userId" = 'ann'"""))
            api.clear_saved_blocks_on_commit(session, ANN)

    await _elsewhere(processes, host_delete)

    reply = sent(await ask(later=True))
    assert not theirs(reply) and mine(reply)


async def test_each_commit_of_a_purge_stores_a_mark(processes, statements) -> None:  # noqa: F811
    await api.purge_user(ANN)

    assert len(statements.writes) >= len(api.MEMORY_PURGE_TABLES) > 1
    assert len(set(statements.writes)) == len(statements.writes)


@pytest.mark.parametrize("form", ["erasing", "clear_on_commit"])
async def test_a_savepoint_stores_no_mark(processes, statements, form) -> None:  # noqa: F811
    async def run(session: AsyncSession) -> None:
        async with session.begin_nested():
            await session.execute(select(1))
        assert statements.writes == []

    if form == "erasing":
        async with ledger_erase.erasing(ANN), _sessions()() as session, session.begin():
            await run(session)
    else:
        async with _sessions()() as session, session.begin():
            api.clear_saved_blocks_on_commit(session, ANN)
            await run(session)

    assert len(statements.writes) == 1


async def test_a_commit_after_an_erase_block_stores_no_mark(processes, statements) -> None:  # noqa: F811
    async with ledger_erase.erasing(ANN):
        pass
    async with _sessions()() as session, session.begin():
        await session.execute(select(1))

    assert statements.writes == []


async def test_an_empty_recall_is_not_run_again_until_an_erase(processes) -> None:  # noqa: F811
    async with _sessions()() as session, session.begin():
        await session.execute(text("DELETE FROM session_memory"))
    assert sent(await ask()) == ""
    async with _sessions()() as session:
        await _seed(session, _row("late", user_id=BOB, session_id="s-late"))

    assert sent(await ask(later=True)) == ""

    await _elsewhere(processes, lambda: _clear(BOB))

    assert "zq-late" in sent(await ask(later=True))


async def test_a_commit_of_another_engine_in_an_erase_stores_no_mark(
    processes,  # noqa: F811
) -> None:
    other = async_sessionmaker(processes.other.engine)

    async with ledger_erase.erasing(ANN):
        async with other() as session, session.begin():
            await session.execute(select(1))
        # A session without an engine commits too.
        async with AsyncSession() as session, session.begin():
            pass

    assert await _mark(ANN) is None


async def test_a_session_without_the_pool_class_stores_the_mark_of_an_erase(processes) -> None:  # noqa: F811
    async with ledger_erase.erasing(ANN):
        async with db_engine.get_untimed_memory_sessionmaker()() as session, session.begin():
            await session.execute(select(1))

    assert await _mark(ANN) is not None


async def test_a_delete_that_removes_no_user_stores_no_mark(processes, statements) -> None:  # noqa: F811
    async with _sessions()() as session, session.begin():
        await api.prune_principals(session, user_ids=[ANN, BOB], org_ids=["org-1", "org-2"])

    assert statements.writes == []


async def test_a_session_that_joins_a_transaction_stores_its_mark_with_it(
    processes,  # noqa: F811
) -> None:
    async with processes.serving.engine.connect() as connection:
        async with connection.begin():
            async with AsyncSession(bind=connection) as session:
                await api.session_memory_delete_by_project(session, user_id=ANN, project=PROJECT)
                await session.commit()
            assert await _mark(ANN) is None

    assert await _mark(ANN) is not None


async def test_the_mark_rows_are_the_last_rows_that_an_erase_writes(
    processes,  # noqa: F811
    statements,  # noqa: F811
) -> None:
    async with AsyncSession(processes.serving.engine, autoflush=False) as session, session.begin():
        session.add(MemorySetting(key="pending", value=1))
        api.clear_saved_blocks_on_commit(session, ANN)

    inserts = [p for s, p in statements.all if s.startswith("INSERT INTO memory_setting")]
    assert len(inserts) == 2 and "pending" in inserts[0] and "memoryEraseMark" in inserts[1]


async def _until_one_waits(processes: _Processes) -> None:  # noqa: F811
    """Return when one session of this database waits for a lock."""
    waiting = text(
        "SELECT count(*) FROM pg_stat_activity"
        " WHERE datname = current_database() AND wait_event_type = 'Lock'"
    )
    async with processes.other.engine.connect() as watcher:
        watcher = await watcher.execution_options(isolation_level="AUTOCOMMIT")
        async with asyncio.timeout(30):
            while not await watcher.scalar(waiting):
                await asyncio.sleep(0.02)


async def test_two_erases_lock_the_mark_rows_in_one_order(processes) -> None:  # noqa: F811
    await _clear(ANN, BOB)
    first, second = sorted(f"memoryEraseMark.{erase_marks.bucket(user)}" for user in (ANN, BOB))
    lock = "SELECT key FROM memory_setting WHERE key = :key FOR UPDATE"

    async def mark_both() -> None:
        async with _sessions()() as session, session.begin():
            # ANN has the later key, so the order of the users is not the order of the keys.
            await session.run_sync(erase_marks.write, [ANN, BOB])

    async with processes.other.engine.connect() as holder:
        await holder.execute(text(lock), {"key": first})
        writer = asyncio.create_task(mark_both())
        await _until_one_waits(processes)
        # The writer waits for the first key, so it holds no later one yet.
        await holder.execute(text(f"{lock} NOWAIT"), {"key": second})
        await holder.rollback()
    await asyncio.wait_for(writer, 30)


async def test_two_erases_at_the_same_time_both_finish(processes) -> None:  # noqa: F811
    await asyncio.wait_for(
        asyncio.gather(
            api.purge_user(ANN), api.purge_user(BOB), api.purge_user(SAME_NUMBER_AS_ANN)
        ),
        60,
    )

    assert await _mark(ANN) and await _mark(BOB)


async def test_one_statement_reads_the_marks_once_for_each_request_with_saved_blocks(
    processes,  # noqa: F811
    statements,  # noqa: F811
) -> None:
    async def reads(request: Any) -> int:
        before = len(statements.reads)
        await request
        return len(statements.reads) - before

    loop_reply = await ask(pin="loop")

    assert await reads(ask()) == 1
    assert await reads(ask(later=True)) == 1
    assert await reads(_side()) == 1
    assert await reads(ask(pin="child", parent_pin_key="pin", later=True)) == 1
    assert await reads(_side("unknown")) == 0
    assert await reads(ask(pin=None)) == 0
    assert await reads(tool_recall()) == 0
    assert await reads(hop(loop_reply, pin="pin")) == 1
    assert await reads(hop(loop_reply, pin=None)) == 0


async def test_no_request_reads_a_mark_while_saved_blocks_are_off(
    processes,  # noqa: F811
    statements,  # noqa: F811
) -> None:
    await api.set_memory_settings({"memoryLedgerEnabled": False})
    loop_reply = await ask(pin="loop")

    await ask()
    await ask(later=True, is_side_request=True)
    await hop(loop_reply, pin="pin")

    assert statements.reads == []
