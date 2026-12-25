"""The cases of the erase marks that need PostgreSQL.

This module has no test of its own. The CI runs a fixed list of PostgreSQL files, so two files of
that list run these cases: test_project_share_pg.py runs what a request does with the marks, and
test_advisory_lock_pg.py runs how an erase writes and locks them. Each case takes the two processes
of test_project_share_pg.py and the record of the mark statements.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from typing import TYPE_CHECKING, Any

import pytest
from sqlalchemy import event, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from memtrunk_memory import api
from memtrunk_memory.injection import erase_marks, ledger_erase
from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.shared import settings_store
from memtrunk_memory.shared.models import MemoryBase, MemorySetting
from memtrunk_memory.shared.platform import engine as db_engine
from tests.project_pool_support import ANN, BOB, ask, hop, mine, sent, theirs, tool_recall
from tests.test_migration_revisions_pg import _url
from tests.test_recall_loop_scope import PROJECT, _row, _seed

if TYPE_CHECKING:
    from tests.test_project_share_pg import _Processes

# It has the mark number of ANN.
SAME_NUMBER_AS_ANN = "user-7"

Case = Callable[["_Processes", "Statements"], Awaitable[None]]


async def elsewhere(processes: _Processes, erase: Callable[[], Awaitable[Any]]) -> None:
    """Run *erase* in the other process."""
    await processes.run_as(processes.other)
    await erase()
    await processes.run_as(processes.serving)


def _sessions() -> async_sessionmaker[AsyncSession]:
    """The sessionmaker of the process that runs now."""
    return db_engine.get_memory_sessionmaker()


async def mark(user_id: str) -> str | None:
    key = f"memoryEraseMark.{erase_marks.bucket(user_id)}"
    async with _sessions()() as session:
        return (await settings_store.get_many(session, (key,))).get(key)


async def side(pin: str = "pin", user_id: str = BOB) -> str:
    """What a side request sends. It sends saved blocks only, and writes nothing."""
    return sent(await ask(user_id, pin, later=True, is_side_request=True))


async def _clear(*user_ids: str) -> None:
    async with _sessions()() as session, session.begin():
        api.clear_saved_blocks_on_commit(session, *user_ids)


class Statements:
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
def statements(processes: _Processes) -> Iterator[Statements]:
    seen = Statements()
    engine = processes.serving.engine.sync_engine
    event.listen(engine, "before_cursor_execute", seen.record)
    yield seen
    event.remove(engine, "before_cursor_execute", seen.record)


# What a request does with the marks.


async def two_users_with_one_number_share_one_mark(
    processes: _Processes, statements: Statements
) -> None:
    first = sent(await ask())

    await elsewhere(processes, lambda: _clear(SAME_NUMBER_AS_ANN))

    assert theirs(first) and await side() == ""
    await _clear(ANN, SAME_NUMBER_AS_ANN)
    assert await mark(ANN) == await mark(SAME_NUMBER_AS_ANN) is not None


async def a_block_with_unknown_owners_is_dropped_by_any_erase(
    processes: _Processes, statements: Statements
) -> None:
    first = sent(await ask())
    ledger_module.ensure_ledger(user_id=BOB, pin_key="pin").unknown_owners = True
    assert await side() == first

    await elsewhere(processes, lambda: _clear("user-0"))

    assert await side() == ""


async def the_public_function_covers_rows_that_a_host_deletes_itself(
    processes: _Processes, statements: Statements
) -> None:
    await ask()

    async def host_delete() -> None:
        async with _sessions()() as session, session.begin():
            await session.execute(text("""DELETE FROM session_memory WHERE "userId" = 'ann'"""))
            api.clear_saved_blocks_on_commit(session, ANN)

    await elsewhere(processes, host_delete)

    reply = sent(await ask(later=True))
    assert not theirs(reply) and mine(reply)


async def an_empty_recall_is_not_run_again_until_an_erase(
    processes: _Processes, statements: Statements
) -> None:
    async with _sessions()() as session, session.begin():
        await session.execute(text("DELETE FROM session_memory"))
    assert sent(await ask()) == ""
    async with _sessions()() as session:
        await _seed(session, _row("late", user_id=BOB, session_id="s-late"))

    assert sent(await ask(later=True)) == ""

    await elsewhere(processes, lambda: _clear(BOB))

    assert "zq-late" in sent(await ask(later=True))


async def one_statement_reads_the_marks_once_for_each_request_with_saved_blocks(
    processes: _Processes, statements: Statements
) -> None:
    async def reads(request: Any) -> int:
        before = len(statements.reads)
        await request
        return len(statements.reads) - before

    loop_reply = await ask(pin="loop")

    assert await reads(ask()) == 1
    assert await reads(ask(later=True)) == 1
    assert await reads(side()) == 1
    assert await reads(ask(pin="child", parent_pin_key="pin", later=True)) == 1
    assert await reads(side("unknown")) == 0
    assert await reads(ask(pin=None)) == 0
    assert await reads(tool_recall()) == 0
    assert await reads(hop(loop_reply, pin="pin")) == 1
    assert await reads(hop(loop_reply, pin=None)) == 0


async def no_request_reads_a_mark_while_saved_blocks_are_off(
    processes: _Processes, statements: Statements
) -> None:
    await api.set_memory_settings({"memoryLedgerEnabled": False})
    loop_reply = await ask(pin="loop")

    await ask()
    await ask(later=True, is_side_request=True)
    await hop(loop_reply, pin="pin")

    assert statements.reads == []


REQUEST_CASES: tuple[Case, ...] = (
    two_users_with_one_number_share_one_mark,
    a_block_with_unknown_owners_is_dropped_by_any_erase,
    the_public_function_covers_rows_that_a_host_deletes_itself,
    an_empty_recall_is_not_run_again_until_an_erase,
    one_statement_reads_the_marks_once_for_each_request_with_saved_blocks,
    no_request_reads_a_mark_while_saved_blocks_are_off,
)


# How an erase writes and locks the marks.


async def each_commit_of_a_purge_stores_a_mark(
    processes: _Processes, statements: Statements
) -> None:
    await api.purge_user(ANN)

    assert len(statements.writes) >= len(api.MEMORY_PURGE_TABLES) > 1
    assert len(set(statements.writes)) == len(statements.writes)


async def a_savepoint_in_an_erase_block_stores_no_mark(
    processes: _Processes, statements: Statements
) -> None:
    async with ledger_erase.erasing(ANN), _sessions()() as session, session.begin():
        async with session.begin_nested():
            await session.execute(select(1))
        assert statements.writes == []

    assert len(statements.writes) == 1


async def a_savepoint_before_the_commit_of_a_clear_stores_no_mark(
    processes: _Processes, statements: Statements
) -> None:
    async with _sessions()() as session, session.begin():
        api.clear_saved_blocks_on_commit(session, ANN)
        async with session.begin_nested():
            await session.execute(select(1))
        assert statements.writes == []

    assert len(statements.writes) == 1


async def a_commit_after_an_erase_block_stores_no_mark(
    processes: _Processes, statements: Statements
) -> None:
    async with ledger_erase.erasing(ANN):
        pass
    async with _sessions()() as session, session.begin():
        await session.execute(select(1))

    assert statements.writes == []


async def a_commit_of_another_engine_in_an_erase_stores_no_mark(
    processes: _Processes, statements: Statements
) -> None:
    other = async_sessionmaker(processes.other.engine)

    async with ledger_erase.erasing(ANN):
        async with other() as session, session.begin():
            await session.execute(select(1))
        # A session without a bind commits too.
        async with AsyncSession() as session, session.begin():
            pass

    assert await mark(ANN) is None


async def a_commit_of_another_database_in_an_erase_stores_no_mark(
    processes: _Processes, statements: Statements
) -> None:
    # This database has no settings table, so a mark write there fails the commit.
    other = create_async_engine(_url("postgres"))
    try:
        async with ledger_erase.erasing(ANN):
            async with AsyncSession(other) as session, session.begin():
                await session.execute(select(1))
    finally:
        await other.dispose()

    assert await mark(ANN) is None


async def a_session_without_the_pool_class_stores_the_mark_of_an_erase(
    processes: _Processes, statements: Statements
) -> None:
    async with ledger_erase.erasing(ANN):
        async with db_engine.get_untimed_memory_sessionmaker()() as session, session.begin():
            await session.execute(select(1))

    assert await mark(ANN) is not None


async def a_clone_of_the_memory_engine_stores_the_mark_of_an_erase(
    processes: _Processes, statements: Statements
) -> None:
    engine = processes.serving.engine
    clone = engine.execution_options(logging_token="host")
    db_engine.use_memory_engine(engine, async_sessionmaker(clone))

    await api.purge_user(ANN)

    assert await mark(ANN) is not None


async def a_sessionmaker_with_binds_stores_the_mark_of_an_erase(
    processes: _Processes, statements: Statements
) -> None:
    maker = async_sessionmaker(binds={MemoryBase: processes.serving.engine})

    async with ledger_erase.erasing(ANN):
        async with maker() as session, session.begin():
            await session.execute(select(MemorySetting))

    assert await mark(ANN) is not None


async def a_session_on_a_joined_connection_stores_the_mark_of_an_erase(
    processes: _Processes, statements: Statements
) -> None:
    async with processes.serving.engine.connect() as connection, connection.begin():
        async with ledger_erase.erasing(ANN), AsyncSession(bind=connection) as session:
            await session.execute(select(1))
            await session.commit()

    assert await mark(ANN) is not None


async def a_delete_that_removes_no_user_stores_no_mark(
    processes: _Processes, statements: Statements
) -> None:
    async with _sessions()() as session, session.begin():
        await api.prune_principals(session, user_ids=[ANN, BOB], org_ids=["org-1", "org-2"])

    assert statements.writes == []


async def a_session_that_joins_a_transaction_stores_its_mark_with_it(
    processes: _Processes, statements: Statements
) -> None:
    async with processes.serving.engine.connect() as connection:
        async with connection.begin():
            async with AsyncSession(bind=connection) as session:
                await api.session_memory_delete_by_project(session, user_id=ANN, project=PROJECT)
                await session.commit()
            assert await mark(ANN) is None

    assert await mark(ANN) is not None


async def the_mark_rows_are_the_last_rows_that_an_erase_writes(
    processes: _Processes, statements: Statements
) -> None:
    async with AsyncSession(processes.serving.engine, autoflush=False) as session, session.begin():
        session.add(MemorySetting(key="pending", value=1))
        api.clear_saved_blocks_on_commit(session, ANN)

    inserts = [p for s, p in statements.all if s.startswith("INSERT INTO memory_setting")]
    assert len(inserts) == 2 and "pending" in inserts[0] and "memoryEraseMark" in inserts[1]


async def _until_one_waits(processes: _Processes) -> None:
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


async def two_erases_lock_the_mark_rows_in_one_order(
    processes: _Processes, statements: Statements
) -> None:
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


async def two_erases_at_the_same_time_both_finish(
    processes: _Processes, statements: Statements
) -> None:
    await asyncio.wait_for(
        asyncio.gather(
            api.purge_user(ANN), api.purge_user(BOB), api.purge_user(SAME_NUMBER_AS_ANN)
        ),
        60,
    )

    assert await mark(ANN) and await mark(BOB)


WRITE_CASES: tuple[Case, ...] = (
    each_commit_of_a_purge_stores_a_mark,
    a_savepoint_in_an_erase_block_stores_no_mark,
    a_savepoint_before_the_commit_of_a_clear_stores_no_mark,
    a_commit_after_an_erase_block_stores_no_mark,
    a_commit_of_another_engine_in_an_erase_stores_no_mark,
    a_commit_of_another_database_in_an_erase_stores_no_mark,
    a_session_without_the_pool_class_stores_the_mark_of_an_erase,
    a_clone_of_the_memory_engine_stores_the_mark_of_an_erase,
    a_sessionmaker_with_binds_stores_the_mark_of_an_erase,
    a_session_on_a_joined_connection_stores_the_mark_of_an_erase,
    a_delete_that_removes_no_user_stores_no_mark,
    a_session_that_joins_a_transaction_stores_its_mark_with_it,
    the_mark_rows_are_the_last_rows_that_an_erase_writes,
    two_erases_lock_the_mark_rows_in_one_order,
    two_erases_at_the_same_time_both_finish,
)
